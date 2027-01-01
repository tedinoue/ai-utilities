// Package mcp implements a minimal, zero-dependency stdio JSON-RPC 2.0 MCP
// server supporting initialize, notifications/initialized, ping, tools/list,
// and tools/call.
package mcp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"sync"
)

type ToolHandler func(args map[string]any) (any, error)

type ToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
	Handler     ToolHandler    `json:"-"`
}

type Server struct {
	Name         string
	Version      string
	Instructions string

	tools   []ToolDef
	toolMap map[string]ToolHandler
	writeMu sync.Mutex
}

func NewServer(name, version, instructions string) *Server {
	return &Server{
		Name:         name,
		Version:      version,
		Instructions: instructions,
		tools:        []ToolDef{},
		toolMap:      make(map[string]ToolHandler),
	}
}

func (s *Server) AddTool(def ToolDef) {
	s.tools = append(s.tools, def)
	s.toolMap[def.Name] = def.Handler
}

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

func (s *Server) writeResponse(w io.Writer, resp rpcResponse) {
	data, err := json.Marshal(resp)
	if err != nil {
		fallback, _ := json.Marshal(rpcResponse{
			JSONRPC: "2.0",
			ID:      resp.ID,
			Error:   &rpcError{Code: -32603, Message: "marshal response failed: " + err.Error()},
		})
		data = fallback
	}
	data = append(data, '\n')
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	_, _ = w.Write(data)
}

// HandleLine processes a single JSON-RPC request line and returns nil if no
// response should be written (e.g., notifications).
func (s *Server) HandleLine(line []byte) *rpcResponse {
	var req rpcRequest
	if err := json.Unmarshal(line, &req); err != nil {
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      json.RawMessage("null"),
			Error:   &rpcError{Code: -32700, Message: "parse error: " + err.Error()},
		}
	}

	// Notifications have no id and expect no response.
	if len(req.ID) == 0 {
		return nil
	}

	switch req.Method {
	case "initialize":
		proto := "2024-11-05"
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		if len(req.Params) > 0 && json.Unmarshal(req.Params, &p) == nil && p.ProtocolVersion != "" {
			proto = p.ProtocolVersion
		}
		res := map[string]any{
			"protocolVersion": proto,
			"capabilities": map[string]any{
				"tools": map[string]any{"listChanged": false},
			},
			"serverInfo": map[string]any{
				"name":    s.Name,
				"version": s.Version,
			},
		}
		if s.Instructions != "" {
			res["instructions"] = s.Instructions
		}
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Result: res}

	case "ping":
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Result: map[string]any{}}

	case "tools/list":
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result:  map[string]any{"tools": s.tools},
		}

	case "tools/call":
		var params struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return &rpcResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Error:   &rpcError{Code: -32602, Message: "invalid params: " + err.Error()},
			}
		}
		handler, ok := s.toolMap[params.Name]
		if !ok {
			return &rpcResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Error:   &rpcError{Code: -32602, Message: fmt.Sprintf("unknown tool: %s", params.Name)},
			}
		}
		if params.Arguments == nil {
			params.Arguments = map[string]any{}
		}
		out, err := handler(params.Arguments)
		if err != nil {
			return &rpcResponse{
				JSONRPC: "2.0",
				ID:      req.ID,
				Result: map[string]any{
					"content": []map[string]any{{"type": "text", "text": err.Error()}},
					"isError": true,
				},
			}
		}
		var text string
		switch v := out.(type) {
		case string:
			text = v
		default:
			b, mErr := json.Marshal(v)
			if mErr != nil {
				text = fmt.Sprintf("%v", v)
			} else {
				text = string(b)
			}
		}
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Result: map[string]any{
				"content": []map[string]any{{"type": "text", "text": text}},
				"isError": false,
			},
		}

	default:
		return &rpcResponse{
			JSONRPC: "2.0",
			ID:      req.ID,
			Error:   &rpcError{Code: -32601, Message: "method not found: " + req.Method},
		}
	}
}

// ServeStdio reads newline-delimited JSON-RPC messages from r and writes
// responses to w. Tool calls run concurrently so a long tool call never stalls
// ping or another tool call.
func (s *Server) ServeStdio(r io.Reader, w io.Writer) error {
	br := bufio.NewReaderSize(r, 1<<20)
	var wg sync.WaitGroup
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 0 {
			trimmed := trimSpaceBytes(line)
			if len(trimmed) > 0 {
				msg := append([]byte(nil), trimmed...)
				wg.Add(1)
				go func() {
					defer wg.Done()
					defer func() {
						if r := recover(); r != nil {
							s.writeResponse(w, rpcResponse{
								JSONRPC: "2.0",
								ID:      json.RawMessage("null"),
								Error:   &rpcError{Code: -32603, Message: fmt.Sprintf("internal panic: %v", r)},
							})
						}
					}()
					if resp := s.HandleLine(msg); resp != nil {
						s.writeResponse(w, *resp)
					}
				}()
			}
		}
		if err == io.EOF {
			wg.Wait()
			return nil
		}
		if err != nil {
			wg.Wait()
			return err
		}
	}
}

func trimSpaceBytes(b []byte) []byte {
	start := 0
	for start < len(b) && (b[start] == ' ' || b[start] == '\t' || b[start] == '\r' || b[start] == '\n') {
		start++
	}
	end := len(b)
	for end > start && (b[end-1] == ' ' || b[end-1] == '\t' || b[end-1] == '\r' || b[end-1] == '\n') {
		end--
	}
	return b[start:end]
}

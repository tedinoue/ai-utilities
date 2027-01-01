// Package sqlite provides a minimal, zero-third-party-dependency CGo wrapper
// around the system libsqlite3 library (with FTS5, Porter stemming, and URI
// open flags).
package sqlite

/*
#cgo LDFLAGS: -lsqlite3
#include <sqlite3.h>
#include <stdlib.h>

static int bind_text_copy(sqlite3_stmt *stmt, int idx, const char *s, int n) {
    return sqlite3_bind_text(stmt, idx, s, n, SQLITE_TRANSIENT);
}

static int bind_blob_copy(sqlite3_stmt *stmt, int idx, const void *p, int n) {
    return sqlite3_bind_blob(stmt, idx, p, n, SQLITE_TRANSIENT);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

// DB wraps a single sqlite3 handle with mutex serialization so concurrent
// goroutines never race on a single connection.
type DB struct {
	mu sync.Mutex
	db *C.sqlite3
}

func openFlags(uri string, flags C.int, busyTimeoutMs int) (*DB, error) {
	cURI := C.CString(uri)
	defer C.free(unsafe.Pointer(cURI))

	var db *C.sqlite3
	rc := C.sqlite3_open_v2(cURI, &db, flags, nil)
	if rc != C.SQLITE_OK {
		msg := "sqlite3_open_v2 failed"
		if db != nil {
			msg = C.GoString(C.sqlite3_errmsg(db))
			C.sqlite3_close(db)
		}
		return nil, fmt.Errorf("sqlite open %q: %s (rc=%d)", uri, msg, int(rc))
	}
	if busyTimeoutMs > 0 {
		C.sqlite3_busy_timeout(db, C.int(busyTimeoutMs))
	}
	return &DB{db: db}, nil
}

// Open opens or creates a read-write SQLite database at path.
func Open(path string) (*DB, error) {
	return openFlags(path, C.SQLITE_OPEN_READWRITE|C.SQLITE_OPEN_CREATE|C.SQLITE_OPEN_URI, 5000)
}

// OpenExisting opens an existing SQLite database read-write WITHOUT SQLITE_OPEN_CREATE.
func OpenExisting(path string) (*DB, error) {
	return openFlags(path, C.SQLITE_OPEN_READWRITE|C.SQLITE_OPEN_URI, 5000)
}

// OpenReadOnly opens an existing SQLite database in read-only mode.
func OpenReadOnly(path string) (*DB, error) {
	return openFlags(path, C.SQLITE_OPEN_READONLY|C.SQLITE_OPEN_URI, 5000)
}

// Close closes the underlying SQLite handle.
func (d *DB) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.db == nil {
		return nil
	}
	rc := C.sqlite3_close_v2(d.db)
	d.db = nil
	if rc != C.SQLITE_OK {
		return fmt.Errorf("sqlite close rc=%d", int(rc))
	}
	return nil
}

func bindArgs(stmt *C.sqlite3_stmt, args []any) error {
	for i, arg := range args {
		idx := C.int(i + 1)
		var rc C.int
		switch v := arg.(type) {
		case nil:
			rc = C.sqlite3_bind_null(stmt, idx)
		case int:
			rc = C.sqlite3_bind_int64(stmt, idx, C.sqlite3_int64(v))
		case int64:
			rc = C.sqlite3_bind_int64(stmt, idx, C.sqlite3_int64(v))
		case float64:
			rc = C.sqlite3_bind_double(stmt, idx, C.double(v))
		case string:
			if len(v) == 0 {
				empty := C.CString("")
				rc = C.bind_text_copy(stmt, idx, empty, 0)
				C.free(unsafe.Pointer(empty))
			} else {
				cs := C.CString(v)
				rc = C.bind_text_copy(stmt, idx, cs, C.int(len(v)))
				C.free(unsafe.Pointer(cs))
			}
		case []byte:
			if v == nil {
				rc = C.sqlite3_bind_null(stmt, idx)
			} else if len(v) == 0 {
				var empty byte
				rc = C.bind_blob_copy(stmt, idx, unsafe.Pointer(&empty), 0)
			} else {
				rc = C.bind_blob_copy(stmt, idx, unsafe.Pointer(&v[0]), C.int(len(v)))
			}
		default:
			return fmt.Errorf("sqlite: unsupported arg type %T at index %d", arg, i)
		}
		if rc != C.SQLITE_OK {
			return fmt.Errorf("sqlite bind arg %d failed rc=%d", i+1, int(rc))
		}
	}
	return nil
}

func (d *DB) prepareLocked(query string) (*C.sqlite3_stmt, error) {
	if d.db == nil {
		return nil, errors.New("sqlite: database is closed")
	}
	cSQL := C.CString(query)
	defer C.free(unsafe.Pointer(cSQL))
	var stmt *C.sqlite3_stmt
	rc := C.sqlite3_prepare_v2(d.db, cSQL, C.int(len(query)), &stmt, nil)
	if rc != C.SQLITE_OK {
		return nil, fmt.Errorf("sqlite prepare: %s", C.GoString(C.sqlite3_errmsg(d.db)))
	}
	if stmt == nil {
		return nil, errors.New("sqlite prepare: empty SQL statement")
	}
	return stmt, nil
}

// Exec prepares, binds, and runs a statement that returns no rows.
func (d *DB) Exec(query string, args ...any) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	stmt, err := d.prepareLocked(query)
	if err != nil {
		return err
	}
	defer C.sqlite3_finalize(stmt)
	if err := bindArgs(stmt, args); err != nil {
		return err
	}
	for {
		rc := C.sqlite3_step(stmt)
		if rc == C.SQLITE_DONE {
			return nil
		}
		if rc == C.SQLITE_ROW {
			continue
		}
		return fmt.Errorf("sqlite exec: %s (rc=%d)", C.GoString(C.sqlite3_errmsg(d.db)), int(rc))
	}
}

// Row holds a single decoded SQLite row: nil, int64, float64, string, or []byte.
type Row []any

func (r Row) String(idx int) string {
	if idx < 0 || idx >= len(r) || r[idx] == nil {
		return ""
	}
	switch v := r[idx].(type) {
	case string:
		return v
	case []byte:
		return string(v)
	default:
		return fmt.Sprintf("%v", v)
	}
}

func (r Row) Int64(idx int) int64 {
	if idx < 0 || idx >= len(r) || r[idx] == nil {
		return 0
	}
	switch v := r[idx].(type) {
	case int64:
		return v
	case float64:
		return int64(v)
	default:
		return 0
	}
}

func (r Row) Bytes(idx int) []byte {
	if idx < 0 || idx >= len(r) || r[idx] == nil {
		return nil
	}
	switch v := r[idx].(type) {
	case []byte:
		return v
	case string:
		return []byte(v)
	default:
		return nil
	}
}

// QueryAll executes a query and materializes all returned rows.
func (d *DB) QueryAll(query string, args ...any) ([]Row, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	stmt, err := d.prepareLocked(query)
	if err != nil {
		return nil, err
	}
	defer C.sqlite3_finalize(stmt)
	if err := bindArgs(stmt, args); err != nil {
		return nil, err
	}

	colCount := int(C.sqlite3_column_count(stmt))
	var rows []Row
	for {
		rc := C.sqlite3_step(stmt)
		if rc == C.SQLITE_DONE {
			return rows, nil
		}
		if rc != C.SQLITE_ROW {
			return nil, fmt.Errorf("sqlite step: %s (rc=%d)", C.GoString(C.sqlite3_errmsg(d.db)), int(rc))
		}
		row := make(Row, colCount)
		for i := 0; i < colCount; i++ {
			ci := C.int(i)
			switch C.sqlite3_column_type(stmt, ci) {
			case C.SQLITE_NULL:
				row[i] = nil
			case C.SQLITE_INTEGER:
				row[i] = int64(C.sqlite3_column_int64(stmt, ci))
			case C.SQLITE_FLOAT:
				row[i] = float64(C.sqlite3_column_double(stmt, ci))
			case C.SQLITE_TEXT:
				ptr := (*C.char)(unsafe.Pointer(C.sqlite3_column_text(stmt, ci)))
				n := C.sqlite3_column_bytes(stmt, ci)
				row[i] = C.GoStringN(ptr, n)
			case C.SQLITE_BLOB:
				ptr := C.sqlite3_column_blob(stmt, ci)
				n := C.sqlite3_column_bytes(stmt, ci)
				if ptr != nil && n > 0 {
					row[i] = C.GoBytes(ptr, n)
				} else {
					row[i] = []byte{}
				}
			}
		}
		rows = append(rows, row)
	}
}

// QueryEach streams rows to fn without allocating a slice of all rows.
// Return false from fn to stop iteration early.
func (d *DB) QueryEach(query string, args []any, fn func(Row) bool) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	stmt, err := d.prepareLocked(query)
	if err != nil {
		return err
	}
	defer C.sqlite3_finalize(stmt)
	if err := bindArgs(stmt, args); err != nil {
		return err
	}

	colCount := int(C.sqlite3_column_count(stmt))
	row := make(Row, colCount)
	for {
		rc := C.sqlite3_step(stmt)
		if rc == C.SQLITE_DONE {
			return nil
		}
		if rc != C.SQLITE_ROW {
			return fmt.Errorf("sqlite step: %s (rc=%d)", C.GoString(C.sqlite3_errmsg(d.db)), int(rc))
		}
		for i := 0; i < colCount; i++ {
			ci := C.int(i)
			switch C.sqlite3_column_type(stmt, ci) {
			case C.SQLITE_NULL:
				row[i] = nil
			case C.SQLITE_INTEGER:
				row[i] = int64(C.sqlite3_column_int64(stmt, ci))
			case C.SQLITE_FLOAT:
				row[i] = float64(C.sqlite3_column_double(stmt, ci))
			case C.SQLITE_TEXT:
				ptr := (*C.char)(unsafe.Pointer(C.sqlite3_column_text(stmt, ci)))
				n := C.sqlite3_column_bytes(stmt, ci)
				row[i] = C.GoStringN(ptr, n)
			case C.SQLITE_BLOB:
				ptr := C.sqlite3_column_blob(stmt, ci)
				n := C.sqlite3_column_bytes(stmt, ci)
				if ptr != nil && n > 0 {
					row[i] = C.GoBytes(ptr, n)
				} else {
					row[i] = []byte{}
				}
			}
		}
		if !fn(row) {
			return nil
		}
	}
}

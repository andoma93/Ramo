package main

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// All model and expert coordinates are indexes into a fixed local catalog.
// The 20-byte revision is an immutable repository identifier. Files have
// independent, pinned SHA-256 digests in the application manifest.
const (
	cachePrepare   byte = 8
	cacheLoad      byte = 9
	cacheRows      byte = 10
	cacheTimedRows byte = 11
	cachePatch     byte = 12
	cacheHeader         = 22
)

type modelShape struct {
	id                                 string
	code                               byte
	first, layers, experts, inner, top int
	dtype                              string
}

var shapes = map[byte]modelShape{
	1: {qwenModel, 1, 0, 48, 128, 768, 8, "BF16"},
	2: {deepseekModel, 2, 1, 27, 64, 1408, 6, "F16"},
}
var pinned = modelstore.Catalog()

func (m modelShape) rowBytes() int { return 3 * 2048 * m.inner / 64 * 36 }
func (m modelShape) asset() modelstore.Model {
	for _, item := range pinned {
		if item.ID == m.id {
			return item
		}
	}
	return modelstore.Model{}
}
func modelFor(body []byte) (modelShape, error) {
	if len(body) < cacheHeader {
		return modelShape{}, errProtocol
	}
	m, ok := shapes[body[1]]
	if !ok || hex.EncodeToString(body[2:cacheHeader]) != m.asset().Revision {
		return modelShape{}, errProtocol
	}
	return m, nil
}
func (bank expertBank) planCached(body []byte) (expertBank, int, error) {
	switch body[0] {
	case cachePrepare, cacheLoad:
		m, err := modelFor(body)
		if err != nil || bank.size != 0 {
			return bank, 0, errProtocol
		}
		slots := body[cacheHeader:]
		if body[0] == cachePrepare {
			if len(slots) != 0 {
				return bank, 0, errProtocol
			}
			return bank, 2, nil
		}
		n := len(slots) / 2
		if len(slots)%2 != 0 || n < 1 || n > m.experts {
			return bank, 0, errProtocol
		}
		seen := map[uint16]bool{}
		for i := 0; i < len(slots); i += 2 {
			key := binary.BigEndian.Uint16(slots[i:])
			if int(slots[i]) < m.first || int(slots[i]) >= m.layers || int(slots[i+1]) >= m.experts || seen[key] {
				return bank, 0, errProtocol
			}
			seen[key] = true
		}
		return expertBank{catalog: m.code, slots: n, coords: string(slots), size: n * m.rowBytes(), width: 2048, top: m.top}, 1, nil
	case cachePatch:
		// The provider updates an existing, fixed-size bank. Keep the old
		// mapping intact on either end until every changed plane is ready.
		m, err := modelFor(body)
		if err != nil || m.code != bank.catalog || bank.slots < 1 || len(bank.coords) != 2*bank.slots {
			return bank, 0, errProtocol
		}
		updates := body[cacheHeader:]
		if len(updates) == 0 || len(updates)%3 != 0 || len(updates)/3 > bank.slots {
			return bank, 0, errProtocol
		}
		coords := []byte(bank.coords)
		seen := map[uint16]bool{}
		for i := 0; i < len(coords); i += 2 {
			seen[binary.BigEndian.Uint16(coords[i:])] = true
		}
		var changed [128]bool
		for i := 0; i < len(updates); i += 3 {
			slot, layer, id := int(updates[i]), int(updates[i+1]), int(updates[i+2])
			key := binary.BigEndian.Uint16(updates[i+1:])
			if slot >= bank.slots || changed[slot] || layer < m.first || layer >= m.layers || id >= m.experts || seen[key] {
				return bank, 0, errProtocol
			}
			copy(coords[2*slot:2*slot+2], updates[i+1:i+3])
			changed[slot], seen[key] = true, true
		}
		bank.coords = string(coords)
		return bank, 1, nil
	case cacheRows, cacheTimedRows:
		if bank.catalog == 0 || len(body) < 2 {
			return bank, 0, errProtocol
		}
		n := int(body[1])
		if n < 1 || n > bank.top || len(body) != 2+n+4096 {
			return bank, 0, errProtocol
		}
		var seen [128]bool
		for _, x := range body[2 : 2+n] {
			if int(x) >= bank.slots || seen[x] {
				return bank, 0, errProtocol
			}
			seen[x] = true
		}
		size := 1 + n*4096
		if body[0] == cacheTimedRows {
			size += expertTimingBytes
		}
		return bank, size, nil
	}
	return bank, 0, errProtocol
}

// Parse only the nine expert planes of requested layers in authenticated
// safetensors shards. No Python, remote file names or tensor descriptors.
type tensorSpan struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}
type expertPlane struct {
	file         *os.File
	base, stride int64
}
type openShard func(context.Context, string, string) (*os.File, error)

func openPlanes(ctx context.Context, m modelShape, coords []byte, open openShard) ([]io.Reader, func(), error) {
	var files []*os.File
	closeAll := func() {
		for _, f := range files {
			f.Close()
		}
	}
	ok := false
	defer func() {
		if !ok {
			closeAll()
		}
	}()
	layers := map[int]bool{}
	for i := 0; i < len(coords); i += 2 {
		layers[int(coords[i])] = true
	}
	planes := map[string]expertPlane{}
	names := []string{"gate_proj", "up_proj", "down_proj"}
	fields := []string{"weight", "scales", "biases"}
	for _, file := range m.asset().Files {
		if !strings.HasSuffix(file.Name, ".safetensors") {
			continue
		}
		f, err := open(ctx, m.id, file.Name)
		if err != nil {
			return nil, nil, err
		}
		files = append(files, f)
		var size uint64
		if binary.Read(f, binary.LittleEndian, &size) != nil || size < 2 || size > 4*MiB || int64(size)+8 >= file.Size {
			return nil, nil, errProtocol
		}
		header := make([]byte, size)
		if _, err := io.ReadFull(f, header); err != nil {
			return nil, nil, err
		}
		var all map[string]json.RawMessage
		if json.Unmarshal(header, &all) != nil {
			return nil, nil, errProtocol
		}
		for layer := range layers {
			for i, name := range names {
				in, out := 2048, m.inner
				if i == 2 {
					in, out = out, in
				}
				for j, key := range fields {
					path := fmt.Sprintf("model.layers.%d.mlp.switch_mlp.%s.%s", layer, name, key)
					raw, found := all[path]
					if !found {
						continue
					}
					dtype, columns, bytes := m.dtype, in/64, 2
					if j == 0 {
						dtype, columns, bytes = "U32", in/8, 4
					}
					var t tensorSpan
					if json.Unmarshal(raw, &t) != nil || t.DType != dtype || len(t.Shape) != 3 || t.Shape[0] != m.experts || t.Shape[1] != out || t.Shape[2] != columns || len(t.Offsets) != 2 {
						return nil, nil, errProtocol
					}
					stride := int64(out * columns * bytes)
					if t.Offsets[0] < 0 || t.Offsets[1] <= t.Offsets[0] || t.Offsets[1] > file.Size-8-int64(size) || t.Offsets[1]-t.Offsets[0] != stride*int64(m.experts) || planes[path].file != nil {
						return nil, nil, errProtocol
					}
					planes[path] = expertPlane{f, 8 + int64(size) + t.Offsets[0], stride}
				}
			}
		}
	}
	var readers []io.Reader
	for _, name := range names {
		for _, key := range fields {
			for i := 0; i < len(coords); i += 2 {
				p := planes[fmt.Sprintf("model.layers.%d.mlp.switch_mlp.%s.%s", coords[i], name, key)]
				if p.file == nil {
					return nil, nil, errProtocol
				}
				readers = append(readers, io.NewSectionReader(p.file, p.base+int64(coords[i+1])*p.stride, p.stride))
			}
		}
	}
	ok = true
	return readers, closeAll, nil
}

type helperCall func([]byte, int) ([]byte, error)

func loadPlanes(ctx context.Context, m modelShape, coords, targets []byte, open openShard, call helperCall, check func(int) bool) error {
	readers, closeAll, err := openPlanes(ctx, m, coords, open)
	if err != nil {
		return err
	}
	defer closeAll()
	stream := io.MultiReader(readers...)
	n := len(coords) / 2
	if !check(0) || ctx.Err() != nil {
		return errUnavailable
	}
	init := []byte{cachePrepare, m.code, byte(n)}
	if len(targets) != 0 {
		if len(targets) != n {
			return errProtocol
		}
		init = append([]byte{cachePatch}, targets...)
	}
	if _, err := call(init, 1); err != nil {
		return err
	}
	frame := make([]byte, chunk+1)
	frame[0] = 2
	size := n * m.rowBytes()
	for pos := 0; pos < size; {
		length := min(chunk, size-pos)
		if ctx.Err() != nil || pos > 0 && pos%(32*MiB) == 0 && !check(pos) {
			return errUnavailable
		}
		if _, err := io.ReadFull(stream, frame[1:1+length]); err != nil {
			return err
		}
		if _, err := call(frame[:1+length], 1); err != nil {
			return err
		}
		pos += length
	}
	if !check(size) {
		return errUnavailable
	}
	return nil
}
func (a *agent) catalogReply(s *session, body []byte, expected int) ([]byte, error) {
	if body[0] != cachePrepare && body[0] != cacheLoad && body[0] != cachePatch {
		return s.compute.expertReply(body, expected)
	}
	m, err := modelFor(body)
	if err != nil || !a.catalog.allowed(m.id) {
		return nil, errWorkload
	}
	if body[0] == cachePrepare {
		status, _ := a.catalog.prepare(s.ctx, m.id)
		return []byte{1, status}, nil
	}
	ctx, stop := context.WithTimeout(s.ctx, expertStep)
	defer stop()
	store, ok := a.catalog.store.(interface {
		OpenVerified(context.Context, string, string) (*os.File, error)
	})
	if !ok {
		return nil, errUnavailable
	}
	if _, err := a.catalog.verified(ctx, m.id); err != nil {
		return nil, err
	}
	coords := body[cacheHeader:]
	var targets []byte
	if body[0] == cachePatch {
		// The validated command carries (slot, layer, expert) triples.
		// Only the changed coordinates ever enter the shard reader.
		updates := coords
		coords = nil
		for i := 0; i < len(updates); i += 3 {
			targets = append(targets, updates[i])
			coords = append(coords, updates[i+1:i+3]...)
		}
	}
	check := func(written int) bool {
		a.mu.Lock()
		defer a.mu.Unlock()
		if len(targets) > 0 {
			// A patch writes directly into the original reservation.
			written = s.bank.size
		}
		return a.authorizedLocked(s) && a.catalog.allowed(m.id) && a.canReserveLocked(expertMinMiB-written/MiB, s.Workload)
	}
	start := time.Now()
	if err := loadPlanes(ctx, m, coords, targets, store.OpenVerified, s.compute.expert, check); err != nil || time.Since(start) > expertStep {
		return nil, errUnavailable
	}
	return []byte{1}, nil
}

package hardware

import (
	"errors"
	"io"
	"io/fs"
	"path"
	"strconv"
	"strings"
)

// Read narrowly selected attributes with hard size limits. Keeping the data
// source injectable lets other platforms run the Linux parsing tests too.
func textFile(root fs.FS, name string, limit int) (string, error) {
	f, err := root.Open(name)
	if err != nil {
		return "", err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, int64(limit)))
	return string(data), err
}

func linuxLabels(root fs.FS) (string, string) {
	data, _ := textFile(root, "proc/cpuinfo", 16384)
	cpu := ""
	for line := range strings.SplitSeq(data, "\n") {
		key, value, found := strings.Cut(line, ":")
		if found && strings.TrimSpace(key) == "model name" {
			cpu = value
			break
		}
	}
	// The PCI vendor and product codes describe a model, not an individual
	// device. No dependency on a PCI database or external utility.
	for card := 0; card < 16; card++ {
		dir := "sys/class/drm/card" + strconv.Itoa(card) + "/device/"
		vendor, err := textFile(root, dir+"vendor", 16)
		if err != nil {
			continue
		}
		product, err := textFile(root, dir+"device", 16)
		if err != nil {
			continue
		}
		vendor = strings.TrimSpace(vendor)
		product = strings.TrimSpace(product)
		if !pciCode(vendor) || !pciCode(product) {
			continue
		}
		name := "PCI GPU"
		switch vendor {
		case "0x1002":
			name = "AMD"
		case "0x10de":
			name = "NVIDIA"
		case "0x8086":
			name = "Intel"
		case "0x106b":
			name = "Apple"
		}
		return cpu, name + " (" + vendor[2:] + ":" + product[2:] + ")"
	}
	return cpu, ""
}

func pciCode(s string) bool {
	if len(s) != 6 || !strings.HasPrefix(s, "0x") {
		return false
	}
	_, err := strconv.ParseUint(s[2:], 16, 16)
	return err == nil
}

func linuxMemory(root fs.FS) (uint64, uint64) {
	data, err := textFile(root, "proc/meminfo", 16384)
	if err != nil {
		return 0, 0
	}
	var total, available uint64
	for line := range strings.SplitSeq(data, "\n") {
		key, raw, _ := strings.Cut(line, ":")
		if key != "MemTotal" && key != "MemAvailable" {
			continue
		}
		fields := strings.Fields(raw)
		if len(fields) != 2 || fields[1] != "kB" {
			continue
		}
		n, err := strconv.ParseUint(fields[0], 10, 54)
		if err != nil {
			continue
		}
		if key == "MemTotal" {
			total = n << 10
		} else {
			available = n << 10
		}
	}
	if total == 0 || available == 0 {
		return total, 0
	}
	return total, cgroupHeadroom(root, min(available, total))
}

const cgroups = "sys/fs/cgroup"

// Apply memory.high and memory.max along the visible cgroup v2 hierarchy.
// Only examine paths under the cgroup mount. A namespace may expose a root
// limit while omitting its ancestors. Never report process or group paths.
func cgroupHeadroom(root fs.FS, available uint64) uint64 {
	if _, err := fs.Stat(root, cgroups+"/cgroup.controllers"); errors.Is(err, fs.ErrNotExist) {
		return available
	} else if err != nil {
		return 0
	}
	data, err := textFile(root, "proc/self/cgroup", 8192)
	if err != nil || len(data) == 8192 {
		return 0
	}
	for line := range strings.SplitSeq(data, "\n") {
		group, ok := strings.CutPrefix(line, "0::/")
		if !ok {
			continue
		}
		dir := cgroups
		if group != "" {
			if !fs.ValidPath(group) || strings.Count(group, "/") >= 32 {
				return 0
			}
			dir += "/" + group
		}
		for {
			available = groupLimit(root, dir, available)
			if available == 0 || dir == cgroups {
				return available
			}
			dir = path.Dir(dir)
		}
	}
	return 0
}

func groupLimit(root fs.FS, dir string, available uint64) uint64 {
	var limit uint64 = ^uint64(0)
	for _, file := range []string{"memory.high", "memory.max"} {
		s, err := textFile(root, dir+"/"+file, 32)
		if errors.Is(err, fs.ErrNotExist) || err == nil && strings.TrimSpace(s) == "max" {
			continue
		}
		if err != nil || len(s) == 32 {
			return 0
		}
		n, err := strconv.ParseUint(strings.TrimSpace(s), 10, 64)
		if err != nil {
			return 0
		}
		limit = min(limit, n)
	}
	if limit == ^uint64(0) {
		return available
	}
	s, err := textFile(root, dir+"/memory.current", 32)
	if err != nil || len(s) == 32 {
		return 0
	}
	used, err := strconv.ParseUint(strings.TrimSpace(s), 10, 64)
	if err != nil || used >= limit {
		return 0
	}
	return min(available, limit-used)
}

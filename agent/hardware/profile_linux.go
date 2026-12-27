package hardware

import "os"

func memory() (uint64, uint64) {
	return linuxMemory(os.DirFS("/"))
}

func labels() (string, string) {
	return linuxLabels(os.DirFS("/"))
}

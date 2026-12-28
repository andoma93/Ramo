package modelstore

import (
	"errors"
	"os"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

func userACL() (*windows.SECURITY_DESCRIPTOR, error) {
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		return nil, err
	}
	return windows.SecurityDescriptorFromString("D:P(A;OICI;FA;;;" + user.User.Sid.String() + ")")
}

func makePrivate(path string) error {
	sd, err := userACL()
	if err != nil {
		return err
	}
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return err
	}
	sa := windows.SecurityAttributes{SecurityDescriptor: sd}
	sa.Length = uint32(unsafe.Sizeof(sa))
	return windows.CreateDirectory(p, &sa)
}

func private(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Win32FileAttributeData)
	return ok && st.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT == 0
}

// Windows exposes the hard link count only through an open handle.
// Reject reparse points before opening and check NumberOfLinks in stamp.
func ordinaryFile(info os.FileInfo) bool { return private(info) }

func stamp(f *os.File) (metadata, error) {
	var st windows.ByHandleFileInformation
	h := windows.Handle(f.Fd())
	if err := windows.GetFileInformationByHandle(h, &st); err != nil {
		return metadata{}, err
	}
	if st.NumberOfLinks != 1 {
		return metadata{}, errUnsafe
	}
	// FILE_BASIC_INFO includes change time, separate from last write time.
	var basic struct {
		Created, Accessed, Modified, Changed int64
		Attributes                           uint32
	}
	if err := windows.GetFileInformationByHandleEx(h, windows.FileBasicInfo, (*byte)(unsafe.Pointer(&basic)), uint32(unsafe.Sizeof(basic))); err != nil {
		return metadata{}, err
	}
	return metadata{uint64(st.VolumeSerialNumber), uint64(st.FileIndexHigh)<<32 | uint64(st.FileIndexLow),
		int64(st.FileSizeHigh)<<32 | int64(st.FileSizeLow), basic.Modified, basic.Changed}, nil
}

func available(path string) (int64, error) {
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return 0, err
	}
	var free uint64
	if err := windows.GetDiskFreeSpaceEx(p, &free, nil, nil); err != nil {
		return 0, err
	}
	return int64(free), nil
}

func lock(root *os.Root) (*os.File, error) {
	want, err := userACL()
	if err != nil {
		return nil, err
	}
	sd, err := windows.GetNamedSecurityInfo(root.Name(), windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	if err != nil || sd.String() == "" || sd.String() != want.String() {
		return nil, errUnsafe
	}
	const name = ".modelstore.lock"
	if info, e := root.Lstat(name); !errors.Is(e, os.ErrNotExist) && (e != nil || !info.Mode().IsRegular() || !private(info)) {
		return nil, errUnsafe
	}
	f, err := root.OpenFile(name, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err := windows.LockFileEx(windows.Handle(f.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &windows.Overlapped{}); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

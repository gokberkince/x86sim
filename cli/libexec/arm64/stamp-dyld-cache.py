#!/usr/bin/env python3
"""x86Sim: make a dyld cache that was built on a Mac describe this copy of its runtime.

    stamp-dyld-cache.py RUNTIME_ROOT [--check]

The iOS 26 runtimes ship no dyld shared cache. The one CoreSimulator builds on a Mac is marked dylibsExpectedOnDisk
and records, for every dylib it took in, the inode and modification time of that dylib's file on that Mac
(dyld_cache_image_info.inode, modTime). dyld_sim takes the cache's copy of a dylib only while the file under the
runtime root has that identity; any other file there is a root that overrides the cache (dyld Loader.cpp,
"rdar://76406035 (load simulator dylibs from cache)"). Here the files have other inodes, so every dylib was a root:
Apple's own libsystem_malloc ran in place of the native heap and stopped launchd_sim ("couldn't find
executable_boothash").

This writes into the cache's image table the identity each dylib's file has here: what a cache built in place would
hold. Only those 16 bytes per image change, and only for a file that is the dylib the cache holds (the same LC_UUID,
on the filesystem of usr/lib/dyld_sim, whose device dyld_sim compares with). Another binary at that path stays what
it is on a Mac: a root. An image with no file keeps its record too (the host's libsystem_kernel, _platform and
_pthread: arm64host answers those with its stubs). A prebuilt cache (iOS 27: no identities) is left alone, and a
second run changes nothing. The boot (x86sim ctl boot) runs it every time, so a runtime that was copied or unpacked
again, whose files then have new inodes, is stamped again.

Exit status: 0 nothing to do or stamped, 1 --check found records to stamp, 2 not possible.
"""
import os
import stat
import struct
import sys

ME = "stamp-dyld-cache"
CACHE = "/System/Library/Caches/com.apple.dyld/dyld_sim_shared_cache_arm64"


class Unusable(Exception):
    pass


def macho_uuid(read):
    """LC_UUID of the arm64 Mach-O that read(offset, size) gives (a thin file, or that slice of a fat one)."""
    base = 0
    head = read(0, 32)
    if head[:4] == b"\xca\xfe\xba\xbe":  # fat_header, big-endian: fat_arch {cputype, cpusubtype, offset, size, align}
        count, = struct.unpack_from(">I", head, 4)
        archs = read(8, 20 * min(count, 16))
        base = next((struct.unpack_from(">I", archs, k + 8)[0] for k in range(0, len(archs) - 19, 20)
                     if struct.unpack_from(">I", archs, k)[0] == 0x0100000C), None)
        if base is None:
            return None
        head = read(base, 32)
    if len(head) < 32 or head[:4] != b"\xcf\xfa\xed\xfe":
        return None
    ncmds, size = struct.unpack_from("<II", head, 16)
    cmds = read(base + 32, size)
    at = 0
    for _ in range(ncmds):
        if at + 8 > len(cmds):
            break
        cmd, cmdsize = struct.unpack_from("<II", cmds, at)
        if cmd == 0x1B:  # LC_UUID
            return cmds[at + 8:at + 24]
        if cmdsize < 8:
            break
        at += cmdsize
    return None


def file_uuid(path):
    try:
        with open(path, "rb") as f:
            return macho_uuid(lambda offset, size: (f.seek(offset), f.read(size))[1])
    except (OSError, struct.error):
        return None


class Cache:
    """The image table of a dyld cache, and its files by address (the main file and its .01, .02, ...)."""

    def __init__(self, path):
        self.files = []
        for suffix in [""] + [f".{n:02d}" for n in range(1, 100)]:
            try:
                f = open(path + suffix, "rb")
            except FileNotFoundError:
                break
            header = f.read(0x200)
            mapping_offset, mapping_count = struct.unpack_from("<II", header, 0x10) if len(header) == 0x200 else (0, 0)
            if not header.startswith(b"dyld_v1") or mapping_offset < 0xE0 or mapping_count > 64:
                raise Unusable(f"{path + suffix} is not a dyld cache this knows")
            f.seek(mapping_offset)  # dyld_cache_mapping_info: address, size, fileOffset, maxProt, initProt
            self.files.append((f, list(struct.iter_unpack("<QQQ8x", f.read(32 * mapping_count)))))
            if not suffix:
                # at 0xdc: formatVersion:8, dylibsExpectedOnDisk:1, simulator:1, ...
                self.on_disk = bool(struct.unpack_from("<I", header, 0xDC)[0] & 0x100)
                # imagesOffset / imagesCount; a header that ends before them has the two at their first place
                self.offset, count = struct.unpack_from("<II", header, 0x1C0 if mapping_offset >= 0x1C8 else 0x18)
                if not 0 < count < 20000:
                    raise Unusable(f"{path}: {count} images")
                f.seek(self.offset)
                self.table = bytearray(f.read(32 * count))
                if len(self.table) != 32 * count:
                    raise Unusable(f"{path} ends inside its image table")
        if not self.files:
            raise FileNotFoundError(path)

    def read(self, address, size):
        for f, mappings in self.files:
            for start, length, offset in mappings:
                if start <= address < start + length:
                    f.seek(offset + address - start)
                    return f.read(size)
        return b""

    def images(self):
        """(index, address, (modTime, inode), path) of every image: dyld_cache_image_info."""
        main = self.files[0][0]
        for i in range(len(self.table) // 32):
            address, mtime, inode, path_offset = struct.unpack_from("<QQQI", self.table, 32 * i)
            main.seek(path_offset)
            yield i, address, (mtime, inode), main.read(1024).split(b"\0")[0]


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    flags = {a for a in argv if a.startswith("--")}
    if len(args) != 1 or flags - {"--check"}:
        sys.stderr.write(__doc__)
        return 2
    root = args[0].rstrip("/")
    try:
        try:
            cache = Cache(root + CACHE)
        except FileNotFoundError:
            return 0  # no cache in this runtime: nothing of this kind to do
        if not cache.on_disk:
            return 0  # prebuilt: dyld does not look at the files
        try:
            device = os.stat(root + "/usr/lib/dyld_sim").st_dev
        except OSError:
            raise Unusable(f"{root} has no usr/lib/dyld_sim") from None
        stamped, absent, roots = 0, [], []
        for i, address, record, path in cache.images():
            try:
                st = os.stat(os.fsencode(root) + path)  # through symlinks, as dyld's stat
            except OSError:
                st = None
            if st is None or not stat.S_ISREG(st.st_mode):
                absent.append(path)
                continue
            here = (st.st_mtime_ns // 1_000_000_000 & 0xFFFFFFFFFFFFFFFF, st.st_ino)
            if record == here and st.st_dev == device:
                continue
            uuid = macho_uuid(lambda offset, size: cache.read(address + offset, size))
            if st.st_dev != device or uuid is None or uuid != file_uuid(os.fsencode(root) + path):
                roots.append(path)
                continue
            struct.pack_into("<QQ", cache.table, 32 * i + 8, *here)
            stamped += 1
        total = len(cache.table) // 32
    except Unusable as e:
        print(f"{ME}: {e}", file=sys.stderr)
        return 2
    except (OSError, struct.error) as e:
        print(f"{ME}: {root + CACHE}: {e}", file=sys.stderr)
        return 2

    def names(paths):
        few = ", ".join(os.path.basename(p).decode(errors="replace") for p in paths[:6])
        return few + (", ..." if len(paths) > 6 else "")

    if (len(absent) + len(roots)) * 2 > total:
        print(f"{ME}: {len(absent)} of the cache's {total} dylibs have no file under {root} and {len(roots)} are other "
              "binaries or on another filesystem: this cache was not built from this runtime", file=sys.stderr)
        return 2
    notes = f"; no file for {names(absent)}" if absent else ""
    if roots:
        notes += f"; roots (other binaries): {names(roots)}"
    if not stamped:
        print(f"{ME}: {total - len(absent) - len(roots)} dylibs of the cache are the files of this runtime{notes}")
        return 0
    if "--check" in flags:
        print(f"{ME}: {stamped} of {total} records describe this runtime's dylibs as they were elsewhere{notes}")
        return 1
    try:
        fd = os.open(root + CACHE, os.O_RDWR)
        try:
            os.pwrite(fd, cache.table, cache.offset)
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        print(f"{ME}: {root + CACHE}: {e.strerror}: {stamped} of its {total} records describe this runtime's dylibs "
              "as they were elsewhere, and dyld_sim would load them from disk", file=sys.stderr)
        return 2
    print(f"{ME}: {stamped} of {total} records now describe the files of this runtime{notes}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

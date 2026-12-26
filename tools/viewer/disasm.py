"""Read View.exe's code: its symbols are still in the file. Nothing is run.

    python -I tools/viewer/disasm.py --viewer PATH/View.exe --symbols "(?i)scrn|joint"
    python -I tools/viewer/disasm.py --viewer PATH/View.exe _CommandDispatch 404c80-404d00

A name is disassembled up to the next symbol, a range (hex addresses) as given. Addresses in the code
get their symbol in {} and text constants in quotes. The output is part of a third-party program:
keep it outside the repository. Windows only (dbgeng.dll).
"""

import argparse
import bisect
import ctypes as C
import hashlib
import os
import re
import struct
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True  # no __pycache__ in the repository
from shots import SHA256  # the one known build

CODEVIEW = 0x693B0  # file offset of the "NB11" symbol block
# record type: (offset of the address in the record, offset of the name)
RECORDS = {0x1007: (4, 10), 0x1008: (4, 10), 0x1009: (4, 10), 0x100A: (28, 35), 0x100B: (28, 35)}


def sections(data):
    """[(address, size in the file, offset in the file)] in section order, which the symbols count from 1."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    count, optional = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    base = struct.unpack_from("<I", data, pe + 52)[0]
    found = []
    for i in range(count):
        address, size, offset = struct.unpack_from("<III", data, pe + 24 + optional + 40 * i + 12)
        found.append((base + address, size, offset))
    return found


def symbols(data, secs):
    """{address: name}"""
    assert data[CODEVIEW:CODEVIEW + 4] == b"NB11"
    directory = CODEVIEW + struct.unpack_from("<I", data, CODEVIEW + 4)[0]
    header, entry, count = struct.unpack_from("<HHI", data, directory)
    found = {}
    for i in range(count):
        kind, _, start, size = struct.unpack_from("<HHII", data, directory + header + entry * i)
        at = CODEVIEW + start
        if kind in (0x129, 0x12A, 0x134):  # global tables: a 16 byte header, then the records
            at, end = at + 16, at + 16 + struct.unpack_from("<I", data, at + 4)[0]
        elif kind in (0x124, 0x125):  # per module: a 4 byte signature
            at, end = at + 4, at + size
        else:
            continue
        while at < end:
            length, record = struct.unpack_from("<HH", data, at)
            if length < 2:
                break
            if record in RECORDS:
                where, name = RECORDS[record]
                offset, segment = struct.unpack_from("<IH", data, at + 4 + where)
                if 0 < segment <= len(secs):
                    text = data[at + 4 + name + 1:at + 4 + name + 1 + data[at + 4 + name]]
                    found.setdefault(secs[segment - 1][0] + offset, text.decode("latin1"))
            at += length + 2
    return found


def constant(data, secs, address):
    """The text at this address of a data section, or None."""
    for start, size, offset in secs[1:]:
        if start <= address < start + size:
            text = re.match(rb"[\t\n\r -~]{4,}(?=\0)", data[offset + address - start:offset + size][:200])
            return text and repr(text.group().decode())
    return None


def method(interface, index, *types):
    table = C.cast(interface, C.POINTER(C.POINTER(C.c_void_p)))[0]
    call = C.WINFUNCTYPE(C.c_long, C.c_void_p, *types)(table[index])
    return lambda *args: call(interface, *args) & 0xFFFFFFFF


def disassembler(path):
    """A function address -> (line, next address), from Windows' debugger engine with the exe opened as an image."""
    os.environ["_NT_SYMBOL_PATH"] = ""  # or it may ask a symbol server
    engine = C.WinDLL(os.path.join(os.environ["SystemRoot"], "System32", "dbgeng.dll"))

    def guid(text):
        return (C.c_char * 16).from_buffer_copy(uuid.UUID(text).bytes_le)

    client, control = C.c_void_p(), C.c_void_p()
    engine.DebugCreate(guid("27fe5639-8407-4f47-8364-ee118fb08ac8"), C.byref(client))
    method(client, 0, C.c_void_p, C.c_void_p)(guid("5182e668-105e-416e-ad92-24ef800424ba"), C.byref(control))
    if method(client, 19, C.c_char_p)(os.fsencode(path)) or method(control, 93, C.c_ulong, C.c_ulong)(0, 10000):
        raise SystemExit("dbgeng could not open the file")
    # Without any command first, every byte reads as "???".
    method(control, 66, C.c_ulong, C.c_char_p, C.c_ulong)(0, b"db 401000 L1", 0)
    one = method(control, 26, C.c_ulonglong, C.c_ulong, C.c_char_p, C.c_ulong, C.c_void_p, C.c_void_p)
    buffer, length, end = C.create_string_buffer(512), C.c_ulong(), C.c_ulonglong()

    def line(address):
        if one(address, 0, buffer, 512, C.byref(length), C.byref(end)) or end.value <= address:
            raise SystemExit(f"cannot disassemble at {address:x}")
        return buffer.value.decode("latin1").rstrip(), end.value

    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", metavar="NAME|START-END")
    ap.add_argument("--viewer", required=True, help="path of View.exe")
    ap.add_argument("--symbols", metavar="REGEX", help="list the symbols whose name matches")
    args = ap.parse_args()
    with open(args.viewer, "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        ap.error("this is not the View.exe the script was written for")
    secs = sections(data)
    names = symbols(data, secs)
    addresses = sorted(names)
    if args.symbols:
        for address in addresses:
            if re.search(args.symbols, names[address]):
                print(f"{address:08x} {names[address]}")
    ranges = []
    for what in args.what:
        if re.fullmatch(r"[0-9a-fA-F]+-[0-9a-fA-F]+", what):
            ranges.append((what, *(int(n, 16) for n in what.split("-"))))
            continue
        start = next((a for a in addresses if names[a] == what), None)
        if start is None:
            ap.error(f"no symbol {what}; search with --symbols")
        after = bisect.bisect_right(addresses, start)
        if after == len(addresses):
            ap.error(f"{what} is the last symbol; give a range, {start:x}-END")
        ranges.append((what, start, addresses[after]))
    if not ranges:
        return

    def note(match):
        value = int(match.group(), 16)
        text = constant(data, secs, value)
        if text:
            return f"{match.group()} {text}"
        i = bisect.bisect_right(addresses, value) - 1
        if value < secs[0][0] or i < 0 or value - addresses[i] >= 0x400:
            return match.group()
        past = value - addresses[i]
        return f"{match.group()}{{{names[addresses[i]]}{f'+{past:x}' if past else ''}}}"

    line = disassembler(args.viewer)
    for what, address, end in ranges:
        print(f"\n=== {what} {address:x}-{end:x}")
        while address < end:
            text, following = line(address)
            parts = text.split(None, 2)  # address, bytes, instruction
            code = re.sub(r"\w+\+0x[0-9a-f]+ (?=\()", "", parts[2] if len(parts) > 2 else "")
            print(parts[0], re.sub(r"\b[0-9a-f]{8}\b", note, code))
            address = following


if __name__ == "__main__":
    main()

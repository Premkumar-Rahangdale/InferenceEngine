import struct, json

with open("model.safetensors", "rb") as f:
    header_size = struct.unpack("<Q", f.read(8))[0]   # first 8 bytes: uint64, little-endian
    header = json.loads(f.read(header_size))

print("header size:", header_size)
for name, info in header.items():
    if name == "__metadata__":
        continue
    print(name, info["dtype"], info["shape"], info["data_offsets"])
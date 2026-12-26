import torch

path = "evolution_model/NA_unified_emulator.pt"
try:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    print("Loaded safely with weights_only=True")
except Exception as err:
    print(f"weights_only=True failed ({err}); falling back to weights_only=False")
    payload = torch.load(path, map_location="cpu", weights_only=False)

print("Top keys:", list(payload.keys()))
print("Metadata:", payload["metadata"])

print("\nStage 1 layer shapes:")
for name in ("clf_layers", "reg_layers", "str_layers"):
    shapes = [(tuple(l["w"].shape), tuple(l["b"].shape)) for l in payload["stage1"][name]]
    print(f"  {name}: {shapes}")

print("\nStage 2 checkpoint keys:")
for k, ckpt in payload["stage2"].items():
    print(f"  {k}: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")
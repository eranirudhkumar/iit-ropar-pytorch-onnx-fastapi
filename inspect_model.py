import onnx

model = onnx.load("artifacts/model.onnx")

print("IR Version:", model.ir_version)

print("Opset:", model.opset_import)

print("\nINPUTS:")

for item in model.graph.input:

    print(item.name)


print("\nOUTPUTS:")

for item in model.graph.output:

    print(item.name)


print("\nOPERATORS:")

for node in model.graph.node:

    print(
        node.op_type,
        node.input,
        "->",
        node.output
    )
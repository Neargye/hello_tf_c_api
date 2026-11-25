# Runtime and performance

## Reuse resources

Load the graph and create the session once. Keep the operation handles. For stateless inference with a fixed input shape, reuse the input tensor with `SetTensorData` after consuming any outputs that share its buffer.

`SetTensorData` writes in place. A graph can retain the input buffer after `RunSession` returns. For example, after `AssignVariableOp` stores an input, writing to that buffer can change the variable. Create a new input tensor for the next value when the graph retains the previous one.

Keep input tensors alive during `RunSession`. The caller owns returned output tensors: release them after use. For a vector, `DeleteTensors(outputs)` frees the tensors and resets the slots to `nullptr` for the next call. For a raw array, reset each slot after deleting its tensor.

The [repeated_inference](../src/repeated_inference.cpp) example runs ten iterations with one session and one input tensor. The regression test compares each iteration with a fresh session and a separately populated input tensor.

## Match the model's input

Check element type, shape, and data layout. For images, use the same resize, channel order, and normalization as during training. See [image_example](../src/image_example.cpp) for tensor construction and [opencv_image_file_example](../src/opencv_image_file_example.cpp) for loading an image file.

Use `CreateStringTensor` for `TF_STRING`; do not copy raw character bytes into string tensor storage.

## Measure

- Use a Release build on the target hardware.
- Warm up the session before timing repeated calls.
- Measure preprocessing separately, and include it when reporting request latency.
- Compare batch sizes and thread counts using representative inputs. Larger batches and more threads are not always faster.

For ordinary local CPU sessions, pass `CreateSessionOptions(intra_threads, inter_threads)` when creating the first session in the process. Subsequent sessions share the default thread pools. Use a fresh process for each thread-count comparison.

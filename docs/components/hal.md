# Hardware abstraction layer — `aik-hal`

Both the KernelAGI and RaBAB designs in the paper put a hardware abstraction
layer between the reasoning and compute layers and the devices (§3.1, §4.4).
In `aik` the HAL is deliberately small: one trait for compute devices and one
in-memory output device.

## `ComputeBackend`

```rust
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, HalError>;
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, HalError>;
}
```

Code above the HAL (scheduler tasks, the CLI, your programs) takes a
`&dyn ComputeBackend` or a generic `B: ComputeBackend`, and does not care
whether work runs on CPU cores, a GPU or an NPU.

### `CpuBackend`

| Constructor | Threads |
|-------------|---------|
| `CpuBackend::new(n)` | `n` |
| `CpuBackend::with_available_parallelism()` / `default()` | `std::thread::available_parallelism()`, falling back to 1 |

`matmul` delegates to `Tensor::matmul_parallel` with the configured thread
count; `add` to `Tensor::add`. Tensor errors are wrapped as
`HalError::Tensor`.

### Adding an accelerator backend

1. Create a crate (for example `aik-hal-wgpu` or `aik-hal-cuda`) that depends
   on `aik-hal`.
2. Implement `ComputeBackend`, uploading the tensors, running the kernel and
   downloading the result.
3. Any `unsafe` needed by the driver bindings stays inside that crate. The
   workspace-level `forbid(unsafe_code)` would need a crate-local
   override with a documented justification.

This is the route for the paper's GPU work (§3.2, `gpu_driver.c`). That code
calls `cudaMemcpy` from kernel space, which cannot work, because the CUDA
runtime is a user-space library.

## `Color`

A packed `0xRRGGBB` value.

- `Color::rgb(r, g, b)`: a `const fn`.
- Named constants: `BLACK`, `WHITE`, `RED`, `GREEN`, `BLUE`, `YELLOW`,
  `CYAN`, `MAGENTA`.
- `Color::from_name("Red")`: case-insensitive lookup of those names.
- `Display` prints the name when there is one, otherwise `#rrggbb`.

## `Framebuffer`

The RaBAB example lowers "draw a red pixel at (100, 50)" to a framebuffer
write (§4.1, §4.4). `Framebuffer` is that device, held in memory:

| Method | Description |
|--------|-------------|
| `new(width, height)` | Black surface; `TooLarge` if `width × height` overflows |
| `set_pixel(x, y, color)` | `OutOfBounds` outside the surface |
| `pixel(x, y) -> Option<Color>` | `None` outside the surface |
| `fill(color)` | Whole surface |
| `lit_pixels()` | Count of non-black pixels |

It can be swapped for a real output (`/dev/fb0`, a window, a PNG writer)
behind the same methods.

## Errors

| Variant | When |
|---------|------|
| `OutOfBounds { x, y, width, height }` | pixel access outside the surface |
| `TooLarge { width, height }` | framebuffer size overflows |
| `Tensor(TensorError)` | a backend tensor operation failed |

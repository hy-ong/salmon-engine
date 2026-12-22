# Third-party code

| file | upstream | version | license |
|---|---|---|---|
| `stb_image.h` | https://github.com/nothings/stb (`stb_image.h` at commit `21866938dc8288aec83f31bb02e655a0d3847cd7`, 2026-12-11) | v2.34 | Public domain (Unlicense) or MIT, at your choice; the full text is at the end of the file |
| `libjpeg-turbo/` (headers only) | https://github.com/libjpeg-turbo/libjpeg-turbo release 3.1.2 (`libjpeg-turbo-3.1.2.tar.gz`, sha256 `8f0012234b464ce50890c490f18194f913a7b1f4e6a03d6644179fa0f867d0cf`, signature checked against the project's signing key `0338C8D8D9FDA62CF9C421BD7EC2DBB6F4DBF434`) | 3.1.2 | IJG License (`libjpeg-turbo/README.ijg`) and Modified BSD; see `libjpeg-turbo/LICENSE.md` |

`stb_image.h` is used unmodified by `src/core/vis_pre.c` for PNG only (`STBI_ONLY_PNG`, `STBI_NO_STDIO`).

## libjpeg-turbo

JPEG is decoded with libjpeg-turbo so that the RGB matches HF transformers bit for bit (HF decodes with torchvision,
whose wheel bundles libjpeg-turbo 3.1.2; Pillow bundles the same version). `src/core/vis_pre.c` calls the libjpeg API
exactly as torchvision's `decode_jpeg.cpp` does (default `JDCT_ISLOW` IDCT and fancy upsampling, CMYK/YCCK read as
CMYK and converted with Pillow's formula, torchvision's source manager that errors when the data runs out).

Only the four API headers are vendored; the library itself is the system `libjpeg.so.8` (DGX OS ships
libjpeg-turbo 2.1.5 as `libjpeg-turbo8`, but not its `-dev` headers, and the host stays at its stock packages).
`jpeglib.h`, `jmorecfg.h` and `jerror.h` are the release's `src/` files unmodified; `jconfig.h` is the file the
release's CMake generates with `-DWITH_JPEG8=ON` (libjpeg v8 ABI, `JPEG_LIB_VERSION 80`, the ABI of `libjpeg.so.8`).

Why this and not vendored sources (checked on the Spark with `tests/vis/pre_test.c` against the HF dumps; every JPEG
test image, including progressive, CMYK, grayscale, EXIF orientations 2–8, odd sizes and the 5000x4000 one, must give
the same decoded RGB, resized RGB and pixel_values as HF):

| libjpeg-turbo used by pre_test | result |
|---|---|
| 3.1.2 built from source, static, NEON on | bit-identical |
| 3.1.2, NEON off at build (`-DWITH_SIMD=OFF`) | bit-identical |
| 3.1.2, NEON off at run time (`JSIMD_FORCENONE=1`) | bit-identical |
| 2.1.5 built from source, static | bit-identical |
| system `libjpeg.so.8` (2.1.5), NEON on / `JSIMD_FORCENONE=1` | bit-identical |
| macOS, Homebrew `jpeg-turbo` 3.2.1 (`libjpeg.8.dylib`); `pre_test` without the HF dumps | bit-identical |

So the decoded pixels do not depend on the version (2.1.5 / 3.1.2) or on SIMD, and linking the system library is
the smallest dependency. The Makefile refuses to link if `libjpeg.so.8` is missing or is not libjpeg-turbo (the bit-for-bit match with HF
was only verified for libjpeg-turbo); `make test` re-checks it.

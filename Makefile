# 依作業系統選後端：macOS → Metal（mk/metal.mk）、其他（DGX Spark）→ CUDA（mk/cuda.mk）
BACKEND ?= $(if $(filter Darwin,$(shell uname -s)),metal,cuda)
BUILD   := build
.DEFAULT_GOAL := all
include mk/$(BACKEND).mk

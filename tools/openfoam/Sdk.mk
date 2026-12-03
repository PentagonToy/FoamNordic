# Imported by an external solver's Make/options.
foamnordic_sdk := $(realpath $(patsubst %/share/foamnordic/Sdk.mk,%,$(lastword $(MAKEFILE_LIST))))
foamnordic_sdk_lib := $(firstword $(wildcard \
    $(foamnordic_sdk)/lib/libfoamnordicOpenFOAM.dylib \
    $(foamnordic_sdk)/lib/libfoamnordicOpenFOAM.so))
ifeq ($(foamnordic_sdk_lib),)
$(error FoamNordic OpenFOAM SDK library missing under $(foamnordic_sdk)/lib. Build FoamNordic for the active OpenFOAM environment)
endif

FOAMNORDIC_INC := -std=c++20 -I"$(foamnordic_sdk)/include"
FOAMNORDIC_LIBS := "$(foamnordic_sdk_lib)" -Wl,-rpath,"$(foamnordic_sdk)/lib"

ifneq ($(wildcard $(foamnordic_sdk)/runtime.yaml),)
foamnordic_sdk_abi := $(shell sed -n 's/^  abi: //p' "$(foamnordic_sdk)/runtime.yaml")
foamnordic_active_abi := openfoam-v$(patsubst v%,%,$(WM_PROJECT_VERSION))-$(WM_OPTIONS)
ifneq ($(foamnordic_sdk_abi),$(foamnordic_active_abi))
$(error FoamNordic SDK ABI $(foamnordic_sdk_abi) does not match $(foamnordic_active_abi). Activate the matching OpenFOAM environment or build its SDK)
endif
endif

ifeq ($(shell uname -s),Darwin)
FOAMNORDIC_LIBS += -Wl,-rpath,"$(FOAM_LIBBIN)" \
    -Wl,-rpath,"$(FOAM_LIBBIN)/$(FOAM_MPI)" \
    -Wl,-rpath,"$(WM_PROJECT_DIR)/env/lib"
endif

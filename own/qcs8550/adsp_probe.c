// AP-side FastRPC capability query. Does not load a DSP module.
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <remote.h>

typedef int (*control_fn)(uint32_t, void *, uint32_t);

static int query(control_fn control, uint32_t attribute, const char *name)
{
    fastrpc_capability cap = {.domain = ADSP_DOMAIN_ID, .attribute_ID = attribute};
    int rc = control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
    if (rc != 0) {
        fprintf(stderr, "aDSP %s query failed (FastRPC rc=0x%x)\n", name, (unsigned)rc);
        return 1;
    }
    printf("aDSP %s = %u (0x%x)\n", name, cap.capability, cap.capability);
    return attribute == DOMAIN_SUPPORT && cap.capability != 1;
}

int main(void)
{
    void *lib = dlopen("libadsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        lib = dlopen("libadsprpc.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "Cannot load libadsprpc.so or .so.0: %s\n", dlerror());
        return 1;
    }
    control_fn control = (control_fn)dlsym(lib, "remote_handle_control");
    if (!control) {
        fprintf(stderr, "FastRPC API unavailable: %s\n", dlerror());
        dlclose(lib);
        return 1;
    }
    int rc = query(control, DOMAIN_SUPPORT, "DOMAIN_SUPPORT");
    if (!rc)
        rc = query(control, ARCH_VER, "ARCH_VER");
    dlclose(lib);
    return rc;
}

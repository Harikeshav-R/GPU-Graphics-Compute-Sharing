// Preflight: headless NVIDIA EGL + desktop OpenGL on the job's one assigned GPU.
// Build with the CUDA driver API, EGL and OpenGL. See the preflight record.
// The UUID is never printed. Any failed check prints FAIL and exits nonzero.
#define EGL_NO_X11
#define MESA_EGL_NO_X11_HEADERS
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <cuda.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using Uuid = std::array<unsigned char, 16>;

[[noreturn]] void fail(const char *what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

void requireEgl(bool ok, const char *what) {
    if (ok) return;
    std::fprintf(stderr, "EGL error 0x%04x\n", static_cast<unsigned>(eglGetError()));
    fail(what);
}

void requireNoGlError(const char *stage) {
    const GLenum error = glGetError();
    if (error == GL_NO_ERROR) return;
    std::fprintf(stderr, "GL error 0x%04x\n", error);
    fail(stage);
}

template <typename F> F eglProc(const char *name) {
    const F function = reinterpret_cast<F>(eglGetProcAddress(name));
    requireEgl(function != nullptr, name);
    return function;
}

bool hasExtension(const char *list, const char *name) {
    const std::size_t length = std::strlen(name);
    for (const char *p = list; p && (p = std::strstr(p, name)); p += length)
        if ((p == list || p[-1] == ' ') && (p[length] == ' ' || p[length] == '\0')) return true;
    return false;
}

int hexValue(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Strict "GPU-8-4-4-4-12"; bytes are in string order.
Uuid parseUuid(const char *text) {
    const char *const invalid = "argument is not a GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx UUID";
    if (std::strlen(text) != 40 || std::strncmp(text, "GPU-", 4) != 0) fail(invalid);
    Uuid uuid{};
    int nibble = 0;
    for (int i = 4; i < 40; ++i) {
        if (i == 12 || i == 17 || i == 22 || i == 27) {
            if (text[i] != '-') fail(invalid);
            continue;
        }
        const int value = hexValue(text[i]);
        if (value < 0) fail(invalid);
        uuid[nibble / 2] = static_cast<unsigned char>(uuid[nibble / 2] << 4 | value);
        ++nibble;
    }
    return uuid;
}

// Reads device metadata only; no display is opened here.
EGLDeviceEXT selectDevice(const Uuid &wanted) {
    const char *client = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
    requireEgl(hasExtension(client, "EGL_EXT_platform_device"), "EGL_EXT_platform_device missing");
    requireEgl(hasExtension(client, "EGL_EXT_device_base") ||
                   (hasExtension(client, "EGL_EXT_device_enumeration") && hasExtension(client, "EGL_EXT_device_query")),
               "EGL device enumeration/query extensions missing");
    const auto queryDevices = eglProc<PFNEGLQUERYDEVICESEXTPROC>("eglQueryDevicesEXT");
    const auto queryString = eglProc<PFNEGLQUERYDEVICESTRINGEXTPROC>("eglQueryDeviceStringEXT");

    EGLint count = 0;
    requireEgl(queryDevices(0, nullptr, &count) && count > 0, "no EGL devices");
    std::vector<EGLDeviceEXT> devices(count);
    requireEgl(queryDevices(count, devices.data(), &count), "eglQueryDevicesEXT");

    EGLDeviceEXT selected = EGL_NO_DEVICE_EXT;
    int uuidMatches = 0, cudaMatches = 0;
    for (EGLint i = 0; i < count; ++i) {
        const char *extensions = queryString(devices[i], EGL_EXTENSIONS);
        requireEgl(extensions != nullptr, "eglQueryDeviceStringEXT");
        if (hasExtension(extensions, "EGL_EXT_device_persistent_id")) {
            const auto queryBinary = eglProc<PFNEGLQUERYDEVICEBINARYEXTPROC>("eglQueryDeviceBinaryEXT");
            Uuid uuid{};
            EGLint size = 0;
            requireEgl(queryBinary(devices[i], EGL_DEVICE_UUID_EXT, static_cast<EGLint>(uuid.size()), uuid.data(), &size) &&
                           size == static_cast<EGLint>(uuid.size()),
                       "EGL_DEVICE_UUID_EXT query");
            if (uuid == wanted) {
                selected = devices[i];
                ++uuidMatches;
            }
        } else if (hasExtension(extensions, "EGL_NV_device_cuda")) {
            // EGL returns a CUdevice handle, not a Slurm or NVML index.
            const auto queryAttrib = eglProc<PFNEGLQUERYDEVICEATTRIBEXTPROC>("eglQueryDeviceAttribEXT");
            EGLAttrib handle = -1;
            if (!queryAttrib(devices[i], EGL_CUDA_DEVICE_NV, &handle)) continue;
            int visible = 0;
            CUdevice assigned;
            if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&visible) != CUDA_SUCCESS || visible != 1 ||
                cuDeviceGet(&assigned, 0) != CUDA_SUCCESS)
                fail("could not resolve a unique CUDA device in the EGL process");
            if (handle != assigned) continue;
            CUuuid id{};
            if (cuDeviceGetUuid(&id, static_cast<CUdevice>(handle)) != CUDA_SUCCESS ||
                std::memcmp(id.bytes, wanted.data(), wanted.size()) != 0)
                fail("EGL CUDA device could not be matched to the assigned GPU UUID");
            selected = devices[i];
            ++cudaMatches;
        }
    }
    std::printf("EGL devices: %d, direct UUID matches: %d, CUDA handle matches: %d\n", count, uuidMatches, cudaMatches);
    if (uuidMatches + cudaMatches != 1) fail("no unique EGL device for the assigned GPU");
    std::printf("Selection method: %s\n",
                uuidMatches ? "EGL_DEVICE_UUID_EXT 16-byte match"
                            : "EGL_CUDA_DEVICE_NV + cuDeviceGetUuid match");
    return selected;
}

// Surfaceless desktop GL on the selected device. No version/profile attributes:
// this requests the compatibility context, as MuJoCo does.
EGLContext makeContext(EGLDeviceEXT device, EGLDisplay &display) {
    const auto getDisplay = eglProc<PFNEGLGETPLATFORMDISPLAYEXTPROC>("eglGetPlatformDisplayEXT");
    display = getDisplay(EGL_PLATFORM_DEVICE_EXT, device, nullptr);
    requireEgl(display != EGL_NO_DISPLAY, "eglGetPlatformDisplayEXT");
    EGLint major = 0, minor = 0;
    requireEgl(eglInitialize(display, &major, &minor), "eglInitialize");

    const auto queryDisplay = eglProc<PFNEGLQUERYDISPLAYATTRIBEXTPROC>("eglQueryDisplayAttribEXT");
    EGLAttrib bound = 0;
    requireEgl(queryDisplay(display, EGL_DEVICE_EXT, &bound) && reinterpret_cast<EGLDeviceEXT>(bound) == device,
               "initialized display is not bound to the selected device");

    const char *version = eglQueryString(display, EGL_VERSION);
    requireEgl(version != nullptr, "eglQueryString(EGL_VERSION)");
    std::printf("EGL version: %d.%d (%s)\n", major, minor, version);

    requireEgl(major > 1 || (major == 1 && minor >= 5) ||
                   hasExtension(eglQueryString(display, EGL_EXTENSIONS), "EGL_KHR_surfaceless_context"),
               "EGL_KHR_surfaceless_context missing");
    requireEgl(eglBindAPI(EGL_OPENGL_API), "eglBindAPI(EGL_OPENGL_API)");
    const EGLint attributes[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                                 EGL_RED_SIZE,     8,               EGL_GREEN_SIZE,      8,
                                 EGL_BLUE_SIZE,    8,               EGL_ALPHA_SIZE,      8,
                                 EGL_NONE};
    EGLConfig config = nullptr;
    EGLint configs = 0;
    requireEgl(eglChooseConfig(display, attributes, &config, 1, &configs) && configs == 1, "eglChooseConfig");
    const EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, nullptr);
    requireEgl(context != EGL_NO_CONTEXT, "eglCreateContext");
    requireEgl(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context), "surfaceless eglMakeCurrent");
    return context;
}

// NVIDIA as vendor also excludes software renderers (llvmpipe, softpipe report Mesa).
void requireNvidiaGl(const Uuid &wanted) {
    const auto *vendor = reinterpret_cast<const char *>(glGetString(GL_VENDOR));
    const auto *renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
    const auto *version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    requireNoGlError("glGetString");
    if (!vendor || !renderer || !version) fail("missing GL strings");
    std::printf("GL vendor: %s\nGL renderer: %s\nGL version: %s\n", vendor, renderer, version);
    if (std::strcmp(vendor, "NVIDIA Corporation") != 0) fail("GL vendor is not NVIDIA (software or wrong driver)");
    const auto *extensions = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
    requireNoGlError("GL extensions");
    if (hasExtension(extensions, "GL_EXT_memory_object") || hasExtension(extensions, "GL_EXT_semaphore")) {
        GLint count = 0;
        glGetIntegerv(GL_NUM_DEVICE_UUIDS_EXT, &count);
        if (count != 1) fail("expected one device for this GL context");
        const auto getUuid = eglProc<PFNGLGETUNSIGNEDBYTEI_VEXTPROC>("glGetUnsignedBytei_vEXT");
        Uuid actual{};
        getUuid(GL_DEVICE_UUID_EXT, 0, actual.data());
        requireNoGlError("GL_DEVICE_UUID_EXT");
        if (actual != wanted) fail("GL context UUID differs from CUDA");
        std::puts("PASS: GL context UUID matched CUDA");
    } else {
        std::puts("GL context UUID extension unavailable; identity checked through EGL only");
    }
}

// Draws one flat triangle into an RGBA8 FBO and compares every pixel.
// In pixel units its legs lie on x = 8 and y = 8 and its hypotenuse on
// x + y = 56.5, so no pixel center touches an edge and coverage is exact.
void drawAndVerify() {
    constexpr int size = 64;
    constexpr unsigned char background[4] = {32, 64, 96, 255};
    constexpr unsigned char foreground[4] = {208, 160, 112, 255};

    GLuint color = 0, framebuffer = 0;
    glGenRenderbuffers(1, &color);
    glBindRenderbuffer(GL_RENDERBUFFER, color);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, size, size);
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("framebuffer incomplete");
    requireNoGlError("framebuffer setup");

    glViewport(0, 0, size, size); // a surfaceless context starts with an empty viewport
    glDisable(GL_DITHER);
    glClearColor(background[0] / 255.0f, background[1] / 255.0f, background[2] / 255.0f, background[3] / 255.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glColor4ubv(foreground);
    glBegin(GL_TRIANGLES); // NDC = pixel / 32 - 1
    glVertex2f(-0.75f, -0.75f);
    glVertex2f(0.515625f, -0.75f);
    glVertex2f(-0.75f, 0.515625f);
    glEnd();
    requireNoGlError("draw");

    std::array<unsigned char, size * size * 4> pixels{};
    glReadPixels(0, 0, size, size, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    requireNoGlError("glReadPixels");

    int inside = 0, outside = 0, mismatches = 0;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const bool covered = x >= 8 && y >= 8 && x + y <= 55;
            if (std::memcmp(&pixels[(y * size + x) * 4], covered ? foreground : background, 4) != 0)
                ++mismatches;
            else
                ++(covered ? inside : outside);
        }
    }
    std::printf("Pixels: %d foreground (expected 820), %d background (expected 3276), %d mismatched\n", inside,
                outside, mismatches);
    if (mismatches != 0) fail("readback differs from expected image");
}

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0); // keep progress if a driver call crashes
    if (argc != 2) fail("usage: egl GPU-<uuid>");
    const Uuid wanted = parseUuid(argv[1]);
    const EGLDeviceEXT device = selectDevice(wanted);

    EGLDisplay display = EGL_NO_DISPLAY;
    const EGLContext context = makeContext(device, display);
    requireNvidiaGl(wanted);
    drawAndVerify();

    requireEgl(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT) &&
                   eglDestroyContext(display, context) && eglTerminate(display),
               "EGL teardown");
    std::puts("PASS: headless NVIDIA EGL/OpenGL draw and exact readback");
    return 0;
}

/* psprecomp -- a window to play in. See include/psprecomp/window.h. */

#include "psprecomp/window.h"
#include "psprecomp/log.h"
#include "psprecomp/hle.h"
#include "psprecomp/render.h"
#include "psprecomp/perf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Start mode: an explicit choice (0 window, 1 full screen) wins; under gamescope
 * full screen otherwise, whatever was remembered (the remembered mode only
 * counts outside a gamescope session); else the remembered word ("fullscreen" /
 * "window"), else a window. Pure, so it is tested without a window. */
int psp_window_resolve_start_mode(int explicit_mode, int gamescope, const char *remembered) {
    if (explicit_mode >= 0) return explicit_mode ? 1 : 0;
    if (gamescope) return 1;
    if (remembered && remembered[0]) return remembered[0] == 'f';
    return 0;
}

#if defined(_WIN32) && !defined(PSPRECOMP_SDL2)

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <xinput.h>

#define W 480
#define H 272

/* PSP button bits (SceCtrlData.Buttons). */
enum {
    B_SELECT = 0x0001, B_START = 0x0008,
    B_UP = 0x0010, B_RIGHT = 0x0020, B_DOWN = 0x0040, B_LEFT = 0x0080,
    B_L = 0x0100, B_R = 0x0200,
    B_TRIANGLE = 0x1000, B_CIRCLE = 0x2000, B_CROSS = 0x4000, B_SQUARE = 0x8000
};

static volatile LONG g_closed;
static int g_scale;
static const char *g_title = "psprecomp";
static uint32_t g_px[W * H];
static unsigned char *g_icon;
static int g_icon_w, g_icon_h;

void psp_window_set_icon(const unsigned char *rgba, int w, int h) {
    free(g_icon);
    g_icon = (unsigned char *)malloc((size_t)w * (size_t)h * 4);
    if (!g_icon) return;
    memcpy(g_icon, rgba, (size_t)w * (size_t)h * 4);
    g_icon_w = w; g_icon_h = h;
}

/* HICON from the RGBA pixels: a 32-bit BGRA colour bitmap plus an empty mask. */
static HICON make_icon(void) {
    if (!g_icon) return NULL;
    const int w = g_icon_w, hh = g_icon_h;
    BITMAPV5HEADER bi;
    ZeroMemory(&bi, sizeof bi);
    bi.bV5Size = sizeof bi; bi.bV5Width = w; bi.bV5Height = -hh;
    bi.bV5Planes = 1; bi.bV5BitCount = 32; bi.bV5Compression = BI_BITFIELDS;
    bi.bV5RedMask = 0x00FF0000; bi.bV5GreenMask = 0x0000FF00;
    bi.bV5BlueMask = 0x000000FF; bi.bV5AlphaMask = 0xFF000000;
    void *bits = NULL;
    HDC dc = GetDC(NULL);
    HBITMAP color = CreateDIBSection(dc, (BITMAPINFO *)&bi, DIB_RGB_COLORS, &bits, NULL, 0);
    ReleaseDC(NULL, dc);
    if (!color || !bits) return NULL;
    uint32_t *d = (uint32_t *)bits;
    for (int i = 0; i < w * hh; i++) {
        const unsigned char *p = g_icon + (size_t)i * 4;
        d[i] = ((uint32_t)p[3] << 24) | ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2];
    }
    HBITMAP mask = CreateBitmap(w, hh, 1, 1, NULL);
    ICONINFO ii;
    ZeroMemory(&ii, sizeof ii);
    ii.fIcon = TRUE; ii.hbmMask = mask; ii.hbmColor = color;
    HICON ic = CreateIconIndirect(&ii);
    DeleteObject(color);
    DeleteObject(mask);
    return ic;
}

static uint32_t keyboard(void) {
    static const struct { int vk; uint32_t bit; } K[] = {
        { VK_UP, B_UP }, { VK_RIGHT, B_RIGHT }, { VK_DOWN, B_DOWN }, { VK_LEFT, B_LEFT },
        { 'Z', B_CROSS }, { 'X', B_CIRCLE }, { 'A', B_SQUARE }, { 'S', B_TRIANGLE },
        { 'Q', B_L }, { 'W', B_R }, { VK_RETURN, B_START }, { VK_BACK, B_SELECT },
    };
    uint32_t b = 0;
    for (size_t i = 0; i < sizeof K / sizeof K[0]; i++)
        if (GetAsyncKeyState(K[i].vk) & 0x8000) b |= K[i].bit;
    return b;
}

/* E / R: the stick pushed left / right (both = centre). */
static void keyboard_stick(uint8_t *ax) {
    const int l = (GetAsyncKeyState('E') & 0x8000) != 0, r = (GetAsyncKeyState('R') & 0x8000) != 0;
    if (l != r) *ax = r ? 255 : 0;
}

static volatile int g_xinput_seen;
int psp_window_pad_kind(void) { return g_xinput_seen ? 1 : 0; }   /* XInput: Xbox buttons */

/* The first XInput controller, if one is connected. */
static uint32_t pad(uint8_t *ax, uint8_t *ay, uint32_t *trig, int *moved) {
    static const struct { WORD x; uint32_t bit; } P[] = {
        { XINPUT_GAMEPAD_DPAD_UP, B_UP }, { XINPUT_GAMEPAD_DPAD_RIGHT, B_RIGHT },
        { XINPUT_GAMEPAD_DPAD_DOWN, B_DOWN }, { XINPUT_GAMEPAD_DPAD_LEFT, B_LEFT },
        { XINPUT_GAMEPAD_A, B_CROSS }, { XINPUT_GAMEPAD_B, B_CIRCLE },
        { XINPUT_GAMEPAD_X, B_SQUARE }, { XINPUT_GAMEPAD_Y, B_TRIANGLE },
        { XINPUT_GAMEPAD_LEFT_SHOULDER, B_L }, { XINPUT_GAMEPAD_RIGHT_SHOULDER, B_R },
        { XINPUT_GAMEPAD_START, B_START }, { XINPUT_GAMEPAD_BACK, B_SELECT },
    };
    XINPUT_STATE s;
    if (XInputGetState(0, &s) != ERROR_SUCCESS) return 0;
    g_xinput_seen = 1;
    uint32_t b = 0;
    for (size_t i = 0; i < sizeof P / sizeof P[0]; i++)
        if (s.Gamepad.wButtons & P[i].x) b |= P[i].bit;
    if (s.Gamepad.bLeftTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD) *trig |= PSP_TRIG_LEFT;
    if (s.Gamepad.bRightTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD) *trig |= PSP_TRIG_RIGHT;
    /* The PSP stick is 0..255 with 128 at rest and y growing downwards. */
    const int lx = s.Gamepad.sThumbLX, ly = s.Gamepad.sThumbLY;
    if (lx * lx + ly * ly > XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE * XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE) {
        *ax = (uint8_t)((lx + 32768) >> 8);
        *ay = (uint8_t)((32767 - ly) >> 8);
        *moved = 1;
    }
    return b;
}

static void paint(HWND h) {
    PAINTSTRUCT ps;
    HDC dc = BeginPaint(h, &ps);
    RECT r;
    GetClientRect(h, &r);
    const int cw = r.right, ch = r.bottom;
    /* Keep the PSP's aspect, black bars around it. */
    int w = cw, hh = cw * H / W;
    if (hh > ch) { hh = ch; w = ch * W / H; }
    const int x0 = (cw - w) / 2, y0 = (ch - hh) / 2;
    PatBlt(dc, 0, 0, cw, y0, BLACKNESS);
    PatBlt(dc, 0, y0 + hh, cw, ch - y0 - hh, BLACKNESS);
    PatBlt(dc, 0, 0, x0, ch, BLACKNESS);
    PatBlt(dc, x0 + w, 0, cw - x0 - w, ch, BLACKNESS);

    if (psp_display_read(g_px) == 0) {
        for (int i = 0; i < W * H; i++) {      /* 0xAABBGGRR to the DIB's BGRA */
            const uint32_t c = g_px[i];
            g_px[i] = (c & 0xFF00FF00u) | ((c & 0xFFu) << 16) | ((c >> 16) & 0xFFu);
        }
        BITMAPINFO bi;
        ZeroMemory(&bi, sizeof bi);
        bi.bmiHeader.biSize = sizeof bi.bmiHeader;
        bi.bmiHeader.biWidth = W;
        bi.bmiHeader.biHeight = -H;            /* top-down */
        bi.bmiHeader.biPlanes = 1;
        bi.bmiHeader.biBitCount = 32;
        bi.bmiHeader.biCompression = BI_RGB;
        SetStretchBltMode(dc, COLORONCOLOR);   /* nearest: crisp pixels */
        StretchDIBits(dc, x0, y0, w, hh, 0, 0, W, H, g_px, &bi, DIB_RGB_COLORS, SRCCOPY);
    } else {
        PatBlt(dc, x0, y0, w, hh, BLACKNESS);
    }
    EndPaint(h, &ps);
}

static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_TIMER: {
        uint8_t ax = 128, ay = 128;
        uint32_t b, trig = 0;
        int moved = 0;
        b = pad(&ax, &ay, &trig, &moved);
        if (GetForegroundWindow() == h) {                   /* keys only when focused */
            b |= keyboard();
            if (!moved) keyboard_stick(&ax);
        }
        psp_ctrl_set_ex(b, ax, ay, trig, moved);
        InvalidateRect(h, NULL, FALSE);
        return 0;
    }
    case WM_PAINT:      paint(h); return 0;
    case WM_ERASEBKGND: return 1;
    case WM_DESTROY:    PostQuitMessage(0); return 0;
    default:            return DefWindowProcA(h, msg, wp, lp);
    }
}

static DWORD WINAPI window_main(LPVOID arg) {
    HANDLE ready = (HANDLE)arg;
    WNDCLASSA wc;
    ZeroMemory(&wc, sizeof wc);
    wc.lpfnWndProc = proc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = "psprecomp_window";
    RegisterClassA(&wc);

    /* Per-monitor pixels, not Windows' blurry bitmap stretch of a DPI-unaware
     * window. With no scale asked for, take the largest whole multiple that
     * fits most of the screen's height. */
    SetProcessDPIAware();
    if (g_scale <= 0) {
        RECT wa;
        SystemParametersInfoA(SPI_GETWORKAREA, 0, &wa, 0);
        g_scale = (int)((wa.bottom - wa.top) * 7 / 10 / H);
        if (g_scale < 1) g_scale = 1;
    }
    RECT r = { 0, 0, W * g_scale, H * g_scale };
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    HWND h = CreateWindowA(wc.lpszClassName, g_title, WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                           CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
                           NULL, NULL, wc.hInstance, NULL);
    if (!h) { InterlockedExchange(&g_closed, 1); SetEvent(ready); return 1; }
    {
        HICON ic = make_icon();
        if (ic) {
            SendMessageA(h, WM_SETICON, ICON_BIG, (LPARAM)ic);
            SendMessageA(h, WM_SETICON, ICON_SMALL, (LPARAM)ic);
        }
    }
    SetTimer(h, 1, 16, NULL);
    SetEvent(ready);

    MSG m;
    while (GetMessageA(&m, NULL, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageA(&m);
    }
    InterlockedExchange(&g_closed, 1);
    return 0;
}

int psp_window_start(const char *title, int scale) {
    if (title) g_title = title;
    g_scale = scale;
    HANDLE ready = CreateEventA(NULL, TRUE, FALSE, NULL);
    HANDLE t = CreateThread(NULL, 0, window_main, ready, 0, NULL);
    if (!t) { CloseHandle(ready); return -1; }
    WaitForSingleObject(ready, INFINITE);       /* the window exists, or failed */
    CloseHandle(ready);
    CloseHandle(t);
    return g_closed ? -1 : 0;
}

int psp_window_closed(void) { return g_closed != 0; }
void psp_window_adopt(void *w) { (void)w; }
void psp_window_stop(void) { g_closed = 1; }
void psp_window_request_close(void) { InterlockedExchange(&g_closed, 1); }
int psp_window_take_escape(void) { return 0; }
int psp_window_set_key(const char *a, const char *k) { (void)a; (void)k; return -1; }
void psp_window_keymap_reset(void) {}
int psp_window_key_name(const char *a, char *b, size_t n) { (void)a; if (n) b[0] = 0; return -1; }
const char *psp_window_action_name(int i) { (void)i; return NULL; }
int psp_window_set_default_key(const char *a, const char *k) { (void)a; (void)k; return -1; }
int psp_window_set_keymap(const char *s) { (void)s; return 0; }
int psp_window_get_keymap(char *b, size_t n) { if (n) b[0] = 0; return 0; }
void psp_window_set_menu_keys(int confirm) { (void)confirm; }
void psp_window_capture(int on) { (void)on; }
int psp_window_capture_key(char *b, size_t n) { (void)b; (void)n; return 0; }
int psp_window_set_pad_button(const char *a, const char *b) { (void)a; (void)b; return -1; }
void psp_window_padmap_reset(void) {}
int psp_window_pad_button_name(const char *a, char *b, size_t n) { (void)a; if (n) b[0] = 0; return -1; }
int psp_window_pad_face(int pos) { (void)pos; return -1; }
void psp_window_pad_capture(int on) { (void)on; }
int psp_window_pad_capture_name(char *b, size_t n) { (void)b; (void)n; return 0; }
uint32_t psp_window_padmap_bits(uint32_t p, uint32_t *t) { (void)p; (void)t; return 0; }
uint32_t psp_window_keymap_bits(const uint8_t *k, int a, int *s, uint32_t *t) { (void)k; (void)a; (void)t; if (s) *s = 0; return 0; }
void psp_window_set_overlay(psp_overlay_fn fn) { (void)fn; }
int psp_window_overlay_apply(uint32_t *px, int w, int h) { (void)px; (void)w; (void)h; return 0; }
void psp_window_set_state_file(const char *path) { (void)path; }
void psp_window_set_start_mode(int mode) { (void)mode; }
void psp_window_set_touch_state(uint32_t buttons, uint8_t lx, uint8_t ly, uint32_t triggers) {
    (void)buttons; (void)lx; (void)ly; (void)triggers;
}
void psp_window_set_overlay_needs_frame(psp_overlay_needs_fn fn) { (void)fn; }
int psp_window_overlay_needs_frame(void) { return 0; }
void psp_window_set_overlay_rects(psp_overlay_rects_fn fn) { (void)fn; }
int psp_window_overlay_rects(int (*r)[4], int max) { (void)r; (void)max; return 0; }
void psp_window_set_overlay_gen(psp_overlay_gen_fn fn) { (void)fn; }
uint64_t psp_window_overlay_gen(void) { return 0; }
int psp_window_vk_flagged(void) { return 0; }
int psp_window_vk_extensions(const char **names, unsigned *n) { (void)names; (void)n; return -1; }
const char *psp_window_vk_error(void) { return "this window is not an SDL window"; }
int psp_window_vk_surface(void *inst, uint64_t *surf) { (void)inst; (void)surf; return -1; }
void psp_window_vk_drawable(int *w, int *h) { *w = 0; *h = 0; }
void psp_window_direct_state(int state) { (void)state; }

#elif defined(PSPRECOMP_SDL2)

/* SDL2 backend (Linux and anything else SDL runs on). Same shape as the Win32
 * one: a host thread of its own that owns the window, polls input into
 * sceCtrl and presents the game's front buffer at ~60 Hz, never waiting on
 * the game. */

#include <SDL.h>
#include <SDL_vulkan.h>
#include <stdatomic.h>
#include "vrr_probe.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
/* Windows opens a question over the game when Shift is held for 8 s or pressed 5 times (the shortcuts of Filter, Sticky and Toggle
 * Keys): off while the game has the keyboard, back as the player had them after. Someone who uses one of them keeps it. */
static void shift_shortcuts(int game_has_keyboard) {
    static int off;
    static STICKYKEYS sk; static TOGGLEKEYS tk; static FILTERKEYS fk;
    if (off == game_has_keyboard) return;
    off = game_has_keyboard;
    if (off) {
        sk.cbSize = sizeof sk; tk.cbSize = sizeof tk; fk.cbSize = sizeof fk;
        if (!SystemParametersInfoA(SPI_GETSTICKYKEYS, sizeof sk, &sk, 0)) sk.dwFlags = SKF_STICKYKEYSON;
        if (!SystemParametersInfoA(SPI_GETTOGGLEKEYS, sizeof tk, &tk, 0)) tk.dwFlags = TKF_TOGGLEKEYSON;
        if (!SystemParametersInfoA(SPI_GETFILTERKEYS, sizeof fk, &fk, 0)) fk.dwFlags = FKF_FILTERKEYSON;
    }
    STICKYKEYS s = sk; TOGGLEKEYS k = tk; FILTERKEYS f = fk;
    if (off) {
        s.dwFlags &= ~(DWORD)(SKF_HOTKEYACTIVE | SKF_CONFIRMHOTKEY);
        k.dwFlags &= ~(DWORD)(TKF_HOTKEYACTIVE | TKF_CONFIRMHOTKEY);
        f.dwFlags &= ~(DWORD)(FKF_HOTKEYACTIVE | FKF_CONFIRMHOTKEY);
    }
    if (!(sk.dwFlags & SKF_STICKYKEYSON)) SystemParametersInfoA(SPI_SETSTICKYKEYS, sizeof s, &s, 0);
    if (!(tk.dwFlags & TKF_TOGGLEKEYSON)) SystemParametersInfoA(SPI_SETTOGGLEKEYS, sizeof k, &k, 0);
    if (!(fk.dwFlags & FKF_FILTERKEYSON)) SystemParametersInfoA(SPI_SETFILTERKEYS, sizeof f, &f, 0);
}
#else
static void shift_shortcuts(int game_has_keyboard) { (void)game_has_keyboard; }
#endif
#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#endif
#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>

#define W 480
#define H 272

enum {
    B_SELECT = 0x0001, B_START = 0x0008,
    B_UP = 0x0010, B_RIGHT = 0x0020, B_DOWN = 0x0040, B_LEFT = 0x0080,
    B_L = 0x0100, B_R = 0x0200,
    B_TRIANGLE = 0x1000, B_CIRCLE = 0x2000, B_CROSS = 0x4000, B_SQUARE = 0x8000
};

static atomic_int g_closed;
static atomic_int g_ready;          /* 0 pending, 1 open, -1 failed */
static int g_scale;
static const char *g_title = "psprecomp";
/* Max internal resolution is 8x (see psp_render_scale); untouched pages cost nothing. */
static uint32_t g_px[W * H * 64];
static unsigned char *g_icon;
static int g_icon_w, g_icon_h;

void psp_window_set_icon(const unsigned char *rgba, int w, int h) {
    free(g_icon);
    g_icon = (unsigned char *)malloc((size_t)w * (size_t)h * 4);
    if (!g_icon) return;
    memcpy(g_icon, rgba, (size_t)w * (size_t)h * 4);
    g_icon_w = w; g_icon_h = h;
}

/* Host keyboard and gamepad are a convenience when someone is playing, and a
 * source of non-determinism when a script is driving: a connected pad with a
 * drifting stick (or a key held down) injects buttons the script never asked
 * for, and the run walks through the menus on its own. Off by default when a
 * script or the dummy video driver is in use; EMOTIONALSENSE_HOST_INPUT=0/1
 * forces it either way. */
static int host_input_enabled(void) {
    static int on = -1;
    if (on >= 0) return on;
    const char *e = getenv("EMOTIONALSENSE_HOST_INPUT");
    if (e && *e) { on = e[0] != '0'; return on; }
    const char *drv = getenv("SDL_VIDEODRIVER");
    on = !(getenv("EMOTIONALSENSE_SCRIPT") || (drv && strcmp(drv, "dummy") == 0));
    return on;
}


/* Configurable keyboard map (round 53). One key per action, stored as a scancode;
 * names are SDL key names (the layout's character, so "z" is where the player's Z is).
 * SDL_SCANCODE_UNKNOWN = no key. */
enum { A_UP, A_DOWN, A_LEFT, A_RIGHT, A_CROSS, A_CIRCLE, A_SQUARE, A_TRIANGLE, A_L, A_R,
       A_START, A_SELECT, A_STICK_L, A_STICK_R, A_TRIG_L, A_TRIG_R, A_SPIN, A_COUNT };
static const char *const k_act_name[A_COUNT] = {
    "up", "down", "left", "right", "cross", "circle", "square", "triangle", "l", "r",
    "start", "select", "stick_left", "stick_right", "trigger_left", "trigger_right", "stick_spin" };
static const uint32_t k_act_bit[A_COUNT] = { B_UP, B_DOWN, B_LEFT, B_RIGHT, B_CROSS, B_CIRCLE,
    B_SQUARE, B_TRIANGLE, B_L, B_R, B_START, B_SELECT, 0, 0, 0, 0, 0 };
static SDL_Scancode k_def[A_COUNT] = {
    SDL_SCANCODE_UP, SDL_SCANCODE_DOWN, SDL_SCANCODE_LEFT, SDL_SCANCODE_RIGHT,
    SDL_SCANCODE_Z, SDL_SCANCODE_X, SDL_SCANCODE_A, SDL_SCANCODE_S, SDL_SCANCODE_Q, SDL_SCANCODE_W,
    SDL_SCANCODE_RETURN, SDL_SCANCODE_BACKSPACE, SDL_SCANCODE_E, SDL_SCANCODE_R,
    SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_UNKNOWN };
static SDL_Scancode g_keys[A_COUNT] = {
    SDL_SCANCODE_UP, SDL_SCANCODE_DOWN, SDL_SCANCODE_LEFT, SDL_SCANCODE_RIGHT,
    SDL_SCANCODE_Z, SDL_SCANCODE_X, SDL_SCANCODE_A, SDL_SCANCODE_S, SDL_SCANCODE_Q, SDL_SCANCODE_W,
    SDL_SCANCODE_RETURN, SDL_SCANCODE_BACKSPACE, SDL_SCANCODE_E, SDL_SCANCODE_R,
    SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_UNKNOWN, SDL_SCANCODE_UNKNOWN };
static atomic_int g_capture;        /* 1: the next key press goes to g_cap_sc, not to the game */
static atomic_int g_cap_sc;
static int g_cap_held;              /* the key just captured stays out of the game until it is let go */

static int reserved_sc(int sc) {
    return sc == SDL_SCANCODE_ESCAPE || sc == SDL_SCANCODE_F9 || sc == SDL_SCANCODE_F11 || sc == SDL_SCANCODE_F12;
}
static int act_index(const char *a) {
    for (int i = 0; a && i < A_COUNT; i++) if (strcmp(a, k_act_name[i]) == 0) return i;
    return -1;
}
static void sc_name(int sc, char *buf, size_t n) {
    if (!n) return;
    const char *nm = sc ? SDL_GetKeyName(SDL_GetKeyFromScancode((SDL_Scancode)sc)) : "";
    if (!*nm) nm = "none";
    snprintf(buf, n, "%s", nm);
    if (buf[0] && !buf[1] && buf[0] >= 'A' && buf[0] <= 'Z') buf[0] = (char)(buf[0] + 32);
}
/* Names a launcher that captures keys in a browser writes, to SDL's. */
static const char *key_alias(const char *n) {
    static const char *const AL[][2] = {
        { "Shift", "Left Shift" }, { "Ctrl", "Left Ctrl" }, { "Alt", "Left Alt" }, { "Page Up", "PageUp" },
        { "Page Down", "PageDown" }, { "Caps Lock", "CapsLock" }, { "Period", "." }, { "Minus", "-" },
        { "Semicolon", ";" }, { "Quote", "'" }, { "Backquote", "`" }, { "BracketLeft", "[" },
        { "BracketRight", "]" }, { "Slash", "/" }, { "Backslash", "\\" } };
    for (size_t i = 0; i < sizeof AL / sizeof AL[0]; i++) if (SDL_strcasecmp(n, AL[i][0]) == 0) return AL[i][1];
    return n;
}
static int name_sc(const char *name) {
    if (!name || !*name || strcmp(name, "none") == 0) return 0;
    char np[32];
    if (SDL_strncasecmp(name, "Numpad ", 7) == 0) { snprintf(np, sizeof np, "Keypad %s", name + 7); name = np; }
    name = key_alias(name);
    SDL_Keycode k = SDL_GetKeyFromName(name);
    const int sc = k == SDLK_UNKNOWN ? 0 : (int)SDL_GetScancodeFromKey(k);
    return sc ? sc : -1;                     /* a name that is no key of this layout is refused, never "none" */
}

int psp_window_set_key(const char *action, const char *key) {
    const int a = act_index(action), sc = name_sc(key);
    if (a < 0 || sc < 0 || (key && strchr(key, ','))) return -1;   /* a comma cannot be written in "cross=z,circle=x" */
    if (reserved_sc(sc)) return -2;
    if (sc == 0 && a < A_TRIG_L) return -1;                 /* only the triggers and the spin may be unbound */
    for (int i = 0; sc && i < A_COUNT; i++)
        if (i != a && (int)g_keys[i] == sc) g_keys[i] = g_keys[a];   /* conflict: the two swap */
    g_keys[a] = (SDL_Scancode)sc;
    return 0;
}
void psp_window_keymap_reset(void) { memcpy(g_keys, k_def, sizeof g_keys); }
int psp_window_set_default_key(const char *action, const char *key) {
    const int a = act_index(action), sc = name_sc(key);
    if (a < 0 || sc < 0 || reserved_sc(sc)) return -1;
    k_def[a] = (SDL_Scancode)sc;
    return 0;
}
int psp_window_key_name(const char *action, char *buf, size_t n) {
    const int a = act_index(action);
    if (a < 0) { if (n) buf[0] = 0; return -1; }
    sc_name(g_keys[a], buf, n);
    return 0;
}
const char *psp_window_action_name(int i) { return i >= 0 && i < A_COUNT ? k_act_name[i] : NULL; }

/* Controller map: one button per action for the first PSP_PAD_ACTIONS actions (up .. select). A source
 * is a button or, past SDL's buttons, a trigger; the first four are the face buttons by position
 * (bottom, right, left, top: the order of cross, circle, square, triangle). */
enum { PS_LT = 6, PS_RT = 7, PS_COUNT = 16 };
static const struct { const char *name[5]; int btn; } k_src[PS_COUNT] = {
    { { "A", "Cross" }, SDL_CONTROLLER_BUTTON_A }, { { "B", "Circle" }, SDL_CONTROLLER_BUTTON_B },
    { { "X", "Square" }, SDL_CONTROLLER_BUTTON_X }, { { "Y", "Triangle" }, SDL_CONTROLLER_BUTTON_Y },
    { { "LB", "L1" }, SDL_CONTROLLER_BUTTON_LEFTSHOULDER }, { { "RB", "R1" }, SDL_CONTROLLER_BUTTON_RIGHTSHOULDER },
    { { "LT", "L2" }, -1 }, { { "RT", "R2" }, -1 },
    { { "LS", "L3" }, SDL_CONTROLLER_BUTTON_LEFTSTICK }, { { "RS", "R3" }, SDL_CONTROLLER_BUTTON_RIGHTSTICK },
    { { "Back", "Select", "Share", "View", "Create" }, SDL_CONTROLLER_BUTTON_BACK },
    { { "Start", "Options", "Menu" }, SDL_CONTROLLER_BUTTON_START },
    { { "D-Pad Up", "DPad Up" }, SDL_CONTROLLER_BUTTON_DPAD_UP }, { { "D-Pad Down", "DPad Down" }, SDL_CONTROLLER_BUTTON_DPAD_DOWN },
    { { "D-Pad Left", "DPad Left" }, SDL_CONTROLLER_BUTTON_DPAD_LEFT }, { { "D-Pad Right", "DPad Right" }, SDL_CONTROLLER_BUTTON_DPAD_RIGHT },
};
#define PAD_DEF { 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 11, 10 }
static const int k_pad_def[PSP_PAD_ACTIONS] = PAD_DEF;
static int g_pad_src[PSP_PAD_ACTIONS] = PAD_DEF;
static atomic_int g_pad_capture;    /* 1: the next button pressed goes to g_pad_cap, the game sees none */
static atomic_int g_pad_cap;        /* source + 1 */

static int src_index(const char *name) {
    for (int i = 0; name && i < PS_COUNT; i++)
        for (int k = 0; k < 5 && k_src[i].name[k]; k++)
            if (SDL_strcasecmp(name, k_src[i].name[k]) == 0) return i;
    return -1;
}
int psp_window_set_pad_button(const char *action, const char *button) {
    const int a = act_index(action), src = src_index(button);
    if (a < 0 || a >= PSP_PAD_ACTIONS || src < 0) return -1;
    for (int i = 0; i < PSP_PAD_ACTIONS; i++)
        if (i != a && g_pad_src[i] == src) g_pad_src[i] = g_pad_src[a];   /* conflict: the two swap */
    g_pad_src[a] = src;
    return 0;
}
void psp_window_padmap_reset(void) { memcpy(g_pad_src, k_pad_def, sizeof g_pad_src); }
int psp_window_pad_button_name(const char *action, char *buf, size_t n) {
    const int a = act_index(action);
    if (a < 0 || a >= PSP_PAD_ACTIONS) { if (n) buf[0] = 0; return -1; }
    snprintf(buf, n, "%s", k_src[g_pad_src[a]].name[0]);
    return 0;
}
int psp_window_pad_face(int pos) {
    if (pos < 0 || pos > 3) return -1;
    const int src = g_pad_src[A_CROSS + pos];
    return src < 4 ? src : -1;
}
void psp_window_pad_capture(int on) { atomic_store(&g_pad_cap, 0); atomic_store(&g_pad_capture, on != 0); }
int psp_window_pad_capture_name(char *buf, size_t n) {
    const int c = atomic_exchange(&g_pad_cap, 0);
    if (!c) return 0;
    snprintf(buf, n, "%s", k_src[c - 1].name[0]);
    return 1;
}
/* The PSP buttons for the pressed sources (bit i = source i); a trigger no action holds keeps its role. */
uint32_t psp_window_padmap_bits(uint32_t pressed, uint32_t *trig) {
    uint32_t b = 0, used = 0;
    for (int a = 0; a < PSP_PAD_ACTIONS; a++) {
        used |= 1u << g_pad_src[a];
        if (pressed & (1u << g_pad_src[a])) b |= k_act_bit[a];
    }
    if (trig) {
        if (pressed & ~used & (1u << PS_LT)) *trig |= PSP_TRIG_LEFT;
        if (pressed & ~used & (1u << PS_RT)) *trig |= PSP_TRIG_RIGHT;
    }
    return b;
}

/* "cross=z,circle=x": resets to the default first, then applies each pair; returns how many were refused. */
int psp_window_set_keymap(const char *spec) {
    int bad = 0;
    psp_window_keymap_reset();
    while (spec && *spec) {
        const char *e = strchr(spec, ','), *q = strchr(spec, '=');
        size_t len = e ? (size_t)(e - spec) : strlen(spec);
        if (q && q < spec + len) {
            char act[32], key[64];
            snprintf(act, sizeof act, "%.*s", (int)(q - spec < 31 ? q - spec : 31), spec);
            snprintf(key, sizeof key, "%.*s", (int)(spec + len - q - 1 < 63 ? spec + len - q - 1 : 63), q + 1);
            if (psp_window_set_key(act, key) != 0) bad++;
        } else if (len) bad++;
        spec = e ? e + 1 : spec + len;
    }
    return bad;
}
/* Only what differs from the default, in the same syntax. */
int psp_window_get_keymap(char *buf, size_t n) {
    size_t o = 0;
    if (n) buf[0] = 0;
    for (int i = 0; i < A_COUNT; i++) {
        if (g_keys[i] == k_def[i]) continue;
        char k[64];
        sc_name(g_keys[i], k, sizeof k);
        int w = snprintf(buf + o, n > o ? n - o : 0, "%s%s=%s", o ? "," : "", k_act_name[i], k);
        if (w < 0 || o + (size_t)w >= n) return -1;
        o += (size_t)w;
    }
    return 0;
}
void psp_window_capture(int on) { atomic_store(&g_cap_sc, 0); atomic_store(&g_capture, on != 0); }
/* The key pressed since psp_window_capture(1): its name, 1; nothing yet, 0. */
int psp_window_capture_key(char *buf, size_t n) {
    const int sc = atomic_exchange(&g_cap_sc, 0);
    if (!sc) return 0;
    sc_name(sc, buf, n);
    return 1;
}

static atomic_int g_pad_kind;       /* kind of what last pressed something (PSP_PAD_KIND_*), 0 none */

/* The buttons for a keyboard state (one byte per scancode), the stick direction (-1, 0, 1) and the triggers. */
uint32_t psp_window_keymap_bits(const uint8_t *ks, int alt, int *stick_dir, uint32_t *trig) {
    uint32_t b = 0;
    for (int i = 0; i < A_STICK_L; i++)
        if (g_keys[i] && ks[g_keys[i]]) b |= k_act_bit[i];
    /* Alt+Enter is the full screen toggle, not START. */
    if (alt && (g_keys[A_START] == SDL_SCANCODE_RETURN || g_keys[A_START] == SDL_SCANCODE_KP_ENTER)) b &= ~(uint32_t)B_START;
    const int l = g_keys[A_STICK_L] && ks[g_keys[A_STICK_L]], r = g_keys[A_STICK_R] && ks[g_keys[A_STICK_R]];
    if (stick_dir) *stick_dir = l == r ? 0 : (r ? 1 : -1);
    if (trig) {
        if (g_keys[A_TRIG_L] && ks[g_keys[A_TRIG_L]]) *trig |= PSP_TRIG_LEFT;
        if (g_keys[A_TRIG_R] && ks[g_keys[A_TRIG_R]]) *trig |= PSP_TRIG_RIGHT;
        const int spin = g_keys[A_SPIN];
        int other = spin == SDL_SCANCODE_LSHIFT ? SDL_SCANCODE_RSHIFT : spin == SDL_SCANCODE_RSHIFT ? SDL_SCANCODE_LSHIFT : 0;
        for (int i = 0; i < A_COUNT; i++) if ((int)g_keys[i] == other) other = 0;
        if ((spin && ks[spin]) || (other && ks[other])) *trig |= PSP_STICK_SPIN;
    }
    return b;
}

/* The fixed keys of the menus (psp_window_set_menu_keys): the player's map cannot take them away. */
uint32_t psp_window_menu_bits(const uint8_t *ks, int alt, uint32_t confirm) {
    uint32_t b = 0;
    if (ks[SDL_SCANCODE_UP]) b |= B_UP;
    if (ks[SDL_SCANCODE_DOWN]) b |= B_DOWN;
    if (ks[SDL_SCANCODE_LEFT]) b |= B_LEFT;
    if (ks[SDL_SCANCODE_RIGHT]) b |= B_RIGHT;
    if (!alt && (ks[SDL_SCANCODE_RETURN] || ks[SDL_SCANCODE_KP_ENTER])) b |= confirm & 0xFFFFu;
    /* a calibration: Space taps the beat (a button of its own), and Escape is only "back", never a button that would tap */
    if (confirm & PSP_MENU_CALIBRATING) { if (ks[SDL_SCANCODE_SPACE]) b |= B_SQUARE; }
    else if (ks[SDL_SCANCODE_ESCAPE]) b |= (confirm & (B_CROSS | B_CIRCLE)) ^ (B_CROSS | B_CIRCLE);
    if (ks[SDL_SCANCODE_LSHIFT]) b |= B_L;
    if (ks[SDL_SCANCODE_RSHIFT]) b |= B_R;
    if (ks[SDL_SCANCODE_TAB]) b |= B_TRIANGLE;
    if (ks[SDL_SCANCODE_BACKSPACE]) b |= B_SELECT;
    if (ks[SDL_SCANCODE_LCTRL] || ks[SDL_SCANCODE_RCTRL]) b |= B_SQUARE;
    return b;
}

static atomic_int g_menu_keys = -1;   /* -1: the host does not say; 0: a song (the player's map); else: a menu, the confirm button */
void psp_window_set_menu_keys(int confirm) { atomic_store(&g_menu_keys, confirm); }

static atomic_int g_esc;            /* Escape presses not yet taken by the host */

/* Escape is a count for the host (take_escape), except in a menu: there it is already the cancel button, and counted too it
 * would be two presses. A calibration keeps the count, since a button would tap. */
static void escape_press(void) {
    const int m = atomic_load(&g_menu_keys);
    if (m <= 0 || (m & PSP_MENU_CALIBRATING)) atomic_fetch_add(&g_esc, 1);
}

/* Test aid: EMOTIONALSENSE_TEST_KEYS="600:Return,700:Escape" holds that key for 6 vblanks from that one. */
static int test_keys(uint8_t *ks) {
    static const char *list; static int init;
    if (!init) { init = 1; list = getenv("EMOTIONALSENSE_TEST_KEYS"); }
    if (!list || !*list) return 0;
    const uint64_t vb = psp_display_vblanks();
    for (const char *p = list; p && *p; p = strchr(p, ','), p = p ? p + 1 : NULL) {
        char *e; const unsigned long long at = strtoull(p, &e, 10);
        if (*e != ':' || vb < at || vb >= at + 6) continue;
        char nm[32]; snprintf(nm, sizeof nm, "%.*s", (int)strcspn(e + 1, ","), e + 1);
        const int sc = name_sc(nm);
        if (sc > 0) ks[sc] = 1;
        static unsigned long long esc_done;          /* no event for a test key: count its press here */
        if (sc == SDL_SCANCODE_ESCAPE && esc_done != at) { esc_done = at; escape_press(); }
    }
    return 1;
}

static uint32_t keyboard(int *stick_dir, uint32_t *trig, int live) {
    if (atomic_load(&g_capture)) { *stick_dir = 0; return 0; }
    static uint8_t stale[SDL_NUM_SCANCODES], was[SDL_NUM_SCANCODES];
    static int last_mode = -1;
    uint8_t ks[SDL_NUM_SCANCODES];
    if (live) memcpy(ks, SDL_GetKeyboardState(NULL), sizeof ks); else memset(ks, 0, sizeof ks);
    test_keys(ks);
    if (g_cap_held) {
        if (!ks[g_cap_held]) g_cap_held = 0;
        else ks[g_cap_held] = 0;
    }
    /* A key held while the menus and the song swap maps (Enter on "Resume") would be a new press of another button. */
    const int menu = atomic_load(&g_menu_keys);
    /* ... or into or out of a calibration, whose Escape is no button: still held on leaving, it would be a new "back". */
    if (menu != last_mode && ((menu > 0) != (last_mode > 0) || ((menu ^ last_mode) & PSP_MENU_CALIBRATING))) memcpy(stale, was, sizeof stale);
    last_mode = menu;
    memcpy(was, ks, sizeof was);
    /* Alt+Enter is the full screen toggle: that Enter is no button, not even after Alt is let go first. */
    const int alt = ks[SDL_SCANCODE_LALT] || ks[SDL_SCANCODE_RALT] || (live && (SDL_GetModState() & KMOD_ALT) != 0);
    if (alt && ks[SDL_SCANCODE_RETURN]) stale[SDL_SCANCODE_RETURN] = 1;
    if (alt && ks[SDL_SCANCODE_KP_ENTER]) stale[SDL_SCANCODE_KP_ENTER] = 1;
    for (int i = 0; i < SDL_NUM_SCANCODES; i++) { if (!ks[i]) stale[i] = 0; else if (stale[i]) ks[i] = 0; }
    uint32_t b;
    if (menu > 0) { *stick_dir = 0; b = psp_window_menu_bits(ks, alt, (uint32_t)menu); }
    else {
        b = psp_window_keymap_bits(ks, alt, stick_dir, trig);
        if (menu == 0 && ks[SDL_SCANCODE_ESCAPE]) b |= B_START;   /* Escape pauses the song */
    }
    if (b) atomic_store(&g_pad_kind, PSP_PAD_KIND_KEYBOARD);
    return b;
}

/* What kind of controller is this, for a host that draws its button names (1 xbox,
 * 2 playstation, 3 switch, 4 steam deck). SDL knows the real type of a physical
 * controller, and of a Steam Input one when the Steam client describes it
 * (SteamVirtualGamepadInfo, SDL 2.30+/sdl2-compat); the Steam virtual pad
 * itself (28de:11ff) says "Xbox 360" and is a Steam Deck's when SteamDeck=1. */
static int pad_kind(SDL_GameController *gc) {
    const Uint16 vid = SDL_GameControllerGetVendor(gc), pid = SDL_GameControllerGetProduct(gc);
    int kind = 1;
    switch (SDL_GameControllerGetType(gc)) {
    case SDL_CONTROLLER_TYPE_PS3: case SDL_CONTROLLER_TYPE_PS4: case SDL_CONTROLLER_TYPE_PS5:
        kind = 2; break;
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_PRO:
#if SDL_VERSION_ATLEAST(2, 24, 0)
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_JOYCON_LEFT:
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT:
    case SDL_CONTROLLER_TYPE_NINTENDO_SWITCH_JOYCON_PAIR:
#endif
        kind = 3; break;
    default: break;
    }
    const char *sd = getenv("SteamDeck");
    const int deck_env = sd && *sd && strcmp(sd, "0") != 0;
    if (vid == 0x28de && pid == 0x1205) kind = 4;                         /* the Deck's own pad */
    else if (kind == 1 && deck_env && vid == 0x28de) kind = 4;           /* Steam's virtual pad on a Deck */
    return kind;
}

#define MAX_PADS 4
int psp_window_pad_kind(void) { return atomic_load(&g_pad_kind); }

static uint32_t pad_pressed(SDL_GameController *gc) {
    uint32_t p = 0;
    for (int i = 0; i < PS_COUNT; i++)
        if (k_src[i].btn >= 0 && SDL_GameControllerGetButton(gc, (SDL_GameControllerButton)k_src[i].btn)) p |= 1u << i;
    if (SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_TRIGGERLEFT)  > 8000) p |= 1u << PS_LT;
    if (SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_TRIGGERRIGHT) > 8000) p |= 1u << PS_RT;
    return p;
}

static uint32_t pad(SDL_GameController *gc, uint32_t pressed, uint8_t *ax, uint8_t *ay, uint32_t *trig, int *moved) {
    if (!gc) return 0;
    const uint32_t b = psp_window_padmap_bits(pressed, trig);
    /* The PSP stick is 0..255 with 128 at rest and y growing downwards --
     * the same direction as SDL's. */
    const int lx = SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_LEFTX);
    const int ly = SDL_GameControllerGetAxis(gc, SDL_CONTROLLER_AXIS_LEFTY);
    if (lx * lx + ly * ly > 7849 * 7849) {
        *ax = (uint8_t)((lx + 32768) >> 8);
        *ay = (uint8_t)((ly + 32768) >> 8);
        *moved = 1;
    }
    return b;
}

/* Whole pixels only when the window is an exact multiple of the frame, which
 * is the case at 1x and at 2x on a 1440p screen. At 4x the frame is 1088 tall
 * and a 1080p window cannot hold it whole, so let SDL scale by aspect instead
 * of cropping the bottom rows. */
static atomic_int g_win_h;          /* drawable height, for --internal-scale auto */
static atomic_int g_win_w;          /* drawable width */
static atomic_int g_desk_h;         /* desktop (output) height */
static atomic_int g_desk_w;
static atomic_int g_start_fs;       /* the window was created full screen */

static void fit_scale(SDL_Renderer *ren, int w, int h) {
    int dw = 0, dh = 0;
    SDL_GetRendererOutputSize(ren, &dw, &dh);
    atomic_store(&g_win_h, dh);
    atomic_store(&g_win_w, dw);
    SDL_RenderSetIntegerScale(ren, (dw > 0 && dh > 0 && dw % w == 0 && dh % h == 0)
                                   ? SDL_TRUE : SDL_FALSE);
}

/* A texture whose scaling is nearest (0) or linear (1): SDL reads the hint when the texture is made. */
static SDL_Texture *mk_tex(SDL_Renderer *ren, int w, int h, int access, int linear) {
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, linear ? "1" : "0");
    return SDL_CreateTexture(ren, SDL_PIXELFORMAT_ABGR8888, access, w, h);
}

/* Shows the frame with --present-filter (round 40). sharp: nearest to a whole multiple of the frame
 * (the middle texture, scaling linear), then linear to the final size; exact multiples stay nearest. */
static SDL_Texture *g_mid;
static int g_mid_w, g_mid_h;
static void show_frame(SDL_Renderer *ren, SDL_Texture *tex, int w, int h) {
    SDL_GetRendererOutputSize(ren, &psp_present_out_w, &psp_present_out_h);
    if (psp_present_filter != 1) { SDL_RenderCopy(ren, tex, NULL, NULL); return; }
    int ow = 0, oh = 0;
    SDL_GetRendererOutputSize(ren, &ow, &oh);
    if (ow <= 0 || oh <= 0 || (ow % w == 0 && oh % h == 0)) { SDL_RenderCopy(ren, tex, NULL, NULL); return; }
    const int kw = (ow + w - 1) / w, kh = (oh + h - 1) / h, kk = kw < kh ? kw : kh;
    const int k = kk >= 2 ? kk : 1;
    if (!g_mid || g_mid_w != w * k || g_mid_h != h * k) {
        if (g_mid) SDL_DestroyTexture(g_mid);
        g_mid = mk_tex(ren, w * k, h * k, SDL_TEXTUREACCESS_TARGET, 1);
        g_mid_w = w * k; g_mid_h = h * k;
    }
    if (!g_mid) { SDL_RenderCopy(ren, tex, NULL, NULL); return; }
    SDL_RenderSetLogicalSize(ren, 0, 0);
    SDL_SetRenderTarget(ren, g_mid);
    SDL_RenderCopy(ren, tex, NULL, NULL);
    SDL_SetRenderTarget(ren, NULL);
    SDL_RenderSetLogicalSize(ren, w, h);
    SDL_RenderCopy(ren, g_mid, NULL, NULL);
}

static SDL_Window *g_win;
static FILE *g_trace;
static atomic_int g_present_state;  /* 0 starting, 1 running, -1 failed */
static atomic_int g_dirty = 1;      /* redraw the last frame (resize, expose) */
static atomic_int g_refit;          /* the window size changed: refit the scale */
#ifdef __ANDROID__
static atomic_int g_paused;         /* 1 while the Android activity is backgrounded */
#endif
static _Atomic uint32_t g_touch_buttons;
static _Atomic uint32_t g_touch_triggers;
static atomic_int g_touch_lx = 128;
static atomic_int g_touch_ly = 128;
static psp_overlay_fn g_overlay;
static psp_overlay_needs_fn g_overlay_needs;
static psp_overlay_rects_fn g_overlay_rects;
static psp_overlay_gen_fn g_overlay_gen;
static uint32_t *g_px_ov;           /* scratch copy the overlay draws on */
static uint32_t *chk_px;            /* the redraw check's second copy */

/* The overlay as a layer (round 64): when the host gives a generation number (psp_window_set_overlay_gen) and the overlay does not
 * read the frame, what it draws is a function of that number only. Drawn once over black and once over white (the two give the
 * colour and the coverage, as in the Vulkan direct present), kept as premultiplied RGBA, and laid over each frame by the
 * rectangle it touches: a still dialog costs a blend of its own box a frame instead of drawing it again. Returns 0 when the
 * overlay draws nothing. */
static uint32_t *g_lay;
static int g_lay_w, g_lay_h, g_lay_on, g_lay_box[4];
static uint64_t g_lay_gen;

static int overlay_layer_apply(uint32_t *px, int w, int h, uint64_t gen) {
    if (!g_lay || w != g_lay_w || h != g_lay_h || gen != g_lay_gen) {
        const size_t n = (size_t)w * (size_t)h;
        if (!g_lay || w != g_lay_w || h != g_lay_h) {
            free(g_lay);
            g_lay = (uint32_t *)malloc(n * 4u * 2u);          /* the layer, then the white pass */
            if (!g_lay) return g_overlay(px, w, h);
        }
        uint32_t *wht = g_lay + n;
        memset(g_lay, 0, n * 4u);
        g_lay_w = w; g_lay_h = h; g_lay_gen = gen;
        g_lay_on = g_overlay(g_lay, w, h);
        if (g_lay_on) {
            memset(wht, 0xFF, n * 4u);
            g_overlay(wht, w, h);
            int x0 = w, y0 = h, x1 = 0, y1 = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    const uint32_t b = g_lay[(size_t)y * w + x], v = wht[(size_t)y * w + x];
                    const uint32_t dr = ((v & 255u) - (b & 255u)) & 255u, dg = (((v >> 8) & 255u) - ((b >> 8) & 255u)) & 255u,
                                   db = (((v >> 16) & 255u) - ((b >> 16) & 255u)) & 255u;
                    const uint32_t a = 255u - (dr + dg + db) / 3u;
                    g_lay[(size_t)y * w + x] = (b & 0x00FFFFFFu) | (a << 24);
                    if (a || (b & 0x00FFFFFFu)) { if (x < x0) x0 = x; if (x >= x1) x1 = x + 1; if (y < y0) y0 = y; if (y >= y1) y1 = y + 1; }
                }
            g_lay_box[0] = x0; g_lay_box[1] = y0; g_lay_box[2] = x1; g_lay_box[3] = y1;
            if (x0 >= x1) g_lay_on = 0;
        }
    }
    if (!g_lay_on) return 0;
    for (int y = g_lay_box[1]; y < g_lay_box[3]; y++)
        for (int x = g_lay_box[0]; x < g_lay_box[2]; x++) {
            const uint32_t l = g_lay[(size_t)y * w + x], ia = 255u - (l >> 24);
            if (ia == 0) { px[(size_t)y * w + x] = l | 0xFF000000u; continue; }       /* opaque: the layer's colour */
            const uint32_t d = px[(size_t)y * w + x];
            /* two channels at once: x * ia / 255 rounded, as (v + (v >> 8)) >> 8 of v = x * ia + 128 */
            uint32_t rb = (d & 0x00FF00FFu) * ia + 0x00800080u, g = (d & 0x0000FF00u) / 256u * ia + 0x80u;
            rb = ((rb + ((rb >> 8) & 0x00FF00FFu)) >> 8) & 0x00FF00FFu;
            g = ((g + (g >> 8)) >> 8) & 0xFFu;
            const uint32_t lrb = l & 0x00FF00FFu, lg = (l >> 8) & 0xFFu;
            uint32_t srb = lrb + rb, sg = lg + g;              /* premultiplied colour + what shows through; clamp each channel */
            srb = (srb | (((srb >> 8) & 0x00010001u) * 255u)) & 0x00FF00FFu;
            if (sg > 255u) sg = 255u;
            px[(size_t)y * w + x] = 0xFF000000u | srb | (sg << 8);
        }
    return 1;
}
static int g_vk_window;             /* created as a Vulkan window (direct present asked for) */
static atomic_int g_direct_state;   /* what the renderer said: 0 not yet, 1 swapchain attached, -1 not available */
static char g_vk_err[256];

/* Owns the SDL renderer: copies the guest's newest frame to the screen. It
 * blocks in SDL_RenderPresent (vsync) without holding up anything else. */
int psp_window_vrr(void);
/* The screen rate high fps paces at: EMOTIONALSENSE_HIGH_FPS_RATE, else the window's display mode, else 60. */
static int hfps_screen_hz(void) {
    int hz = 0;
    const char *e = getenv("EMOTIONALSENSE_HIGH_FPS_RATE");
    if (e && *e) hz = atoi(e);
    if (hz <= 0 && g_win) {
        SDL_DisplayMode dm;
        if (SDL_GetCurrentDisplayMode(SDL_GetWindowDisplayIndex(g_win), &dm) == 0) hz = dm.refresh_rate;
    }
    if (hz < 30 || hz > 1000) hz = 60;
    return psp_render_high_fps_60 && hz <= 62 && !psp_window_vrr() ? 75 : hz;
}

/* Is the screen in variable refresh mode right now? 1 yes, 0 no, -1 cannot tell (`why` says). Linux: GNOME's mutter tells which
 * mode of each monitor is the current one and whether it is "variable" (D-Bus, read with gdbus, no privilege); /sys/class/drm
 * vrr_capable only says the monitor can, not that it is on, so it is not used. Other desktops, X11 and Windows: unknown (Windows
 * has no call that says a screen is in G-Sync/FreeSync mode; DXGI only says tearing is allowed). */
/* Under gamescope (Steam Deck game mode, or a nested session): the compositor keeps the newest frame and shows it at its own rate. */
static const char *gamescope_how(void) {
    if (getenv("GAMESCOPE_WAYLAND_DISPLAY")) return "GAMESCOPE_WAYLAND_DISPLAY set";
    const char *d = getenv("XDG_CURRENT_DESKTOP");
    if (d && strstr(d, "gamescope")) return "XDG_CURRENT_DESKTOP";
    if (getenv("ENABLE_GAMESCOPE_WSI")) return "ENABLE_GAMESCOPE_WSI set";
    return NULL;
}

#if defined(__linux__) && !defined(__ANDROID__)
/* Output of a command (stdout only, at most `secs` seconds); empty when the tool does not exist or says nothing. */
static char g_probe_buf[262144];
static size_t probe_run(const char *cmd, int secs) {
    char c[512];
    snprintf(c, sizeof c, "timeout %d %s 2>/dev/null", secs, cmd);
    FILE *f = popen(c, "r");
    if (!f) return 0;
    size_t n = fread(g_probe_buf, 1, sizeof g_probe_buf - 1, f);
    pclose(f);
    g_probe_buf[n] = 0;
    return n;
}

/* One property of the root window of the X display, read with the libX11 SDL already loads (dlopen, no xprop). -1 absent. */
static long probe_x_prop(void *x11, void *dpy, const char *name) {
    typedef unsigned long (*atom_fn)(void *, const char *, int);
    typedef unsigned long (*root_fn)(void *);
    typedef int (*get_fn)(void *, unsigned long, unsigned long, long, long, int, unsigned long, unsigned long *, int *, unsigned long *, unsigned long *, unsigned char **);
    typedef int (*free_fn)(void *);
    atom_fn ia = (atom_fn)dlsym(x11, "XInternAtom");
    root_fn rw = (root_fn)dlsym(x11, "XDefaultRootWindow");
    get_fn gp = (get_fn)dlsym(x11, "XGetWindowProperty");
    free_fn xf = (free_fn)dlsym(x11, "XFree");
    if (!ia || !rw || !gp || !xf) return -1;
    unsigned long type, n, after; int fmt; unsigned char *data = NULL;
    long v = -1;
    if (gp(dpy, rw(dpy), ia(dpy, name, 1), 0, 1, 0, 0 /* AnyPropertyType */, &type, &fmt, &n, &after, &data) == 0 && data) {
        if (n >= 1 && fmt == 32) v = (long)*(unsigned long *)data;   /* format 32 comes back as C longs */
        xf(data);
    }
    return v;
}

static int probe_gamescope(char *raw, size_t rawsz, const char **why) {
    const char *dn = getenv("DISPLAY");
    if (!dn || !*dn) { *why = "gamescope, but no X display to read its VRR properties from"; return -1; }
    void *x11 = dlopen("libX11.so.6", RTLD_LAZY | RTLD_LOCAL);
    typedef void *(*open_fn)(const char *);
    typedef int (*close_fn)(void *);
    open_fn xo = x11 ? (open_fn)dlsym(x11, "XOpenDisplay") : NULL;
    close_fn xc = x11 ? (close_fn)dlsym(x11, "XCloseDisplay") : NULL;
    void *dpy = xo ? xo(dn) : NULL;
    if (!dpy) { *why = "gamescope, but libX11 or the X display is not usable"; return -1; }
    long en = probe_x_prop(x11, dpy, "GAMESCOPE_VRR_ENABLED"), cap = probe_x_prop(x11, dpy, "GAMESCOPE_VRR_CAPABLE"),
         fb = probe_x_prop(x11, dpy, "GAMESCOPE_VRR_FEEDBACK");
    if (xc) xc(dpy);
    char from[24] = "";
    if (en < 0) {
        /* Round 42e3: gamescope sets these on the root of its *primary* Xwayland (the one Steam's client runs on); a game started by
         * Steam runs on the second one (STEAM_GAME_DISPLAY_0), where they are absent (measured with gamescope 3.17 --xwayland-count 2:
         * DISPLAY=:2 has them, :3 does not). Look at the other X displays of this session, :0 to :9, for a root that has them. */
        for (int n = 0; n < 10 && en < 0; n++) {
            char name[16], sock[48];
            snprintf(name, sizeof name, ":%d", n);
            snprintf(sock, sizeof sock, "/tmp/.X11-unix/X%d", n);
            if (strcmp(name, dn) == 0 || access(sock, F_OK) != 0) continue;
            void *d2 = xo(name);
            if (!d2) continue;
            const long e2 = probe_x_prop(x11, d2, "GAMESCOPE_VRR_ENABLED");
            if (e2 >= 0) {
                en = e2; cap = probe_x_prop(x11, d2, "GAMESCOPE_VRR_CAPABLE"); fb = probe_x_prop(x11, d2, "GAMESCOPE_VRR_FEEDBACK");
                snprintf(from, sizeof from, " from %s", name);
            }
            if (xc) xc(d2);
        }
    }
    snprintf(raw, rawsz, "GAMESCOPE_VRR_ENABLED=%ld GAMESCOPE_VRR_CAPABLE=%ld GAMESCOPE_VRR_FEEDBACK=%ld (-1 absent)%s", en, cap, fb, from);
    const int r = vrr_gamescope(en, cap);
    if (r < 0) *why = "gamescope, but the X display has no GAMESCOPE_VRR_ENABLED (not gamescope's X server)";
    return r;
}

static int env_has(const char *name, const char *sub) { const char *v = getenv(name); return v && vrr_find_ci(v, sub); }

/* Source order follows the environment; each source is one tool or one property read (<= 2 s), run once. */
static int vrr_detect(const char **why, const char **src, char *raw, size_t rawsz) {
    int r = -1, tried = 0;
    raw[0] = 0;
    if (gamescope_how()) {
        *src = "gamescope X properties";
        r = probe_gamescope(raw, rawsz, why);
        return r;
    }
    struct { const char *src, *cmd; int (*parse)(const char *); const char *tool; int match; } t[5] = {
        { "GNOME mutter DisplayConfig", "gdbus call --session --dest org.gnome.Mutter.DisplayConfig --object-path /org/gnome/Mutter/DisplayConfig "
          "--method org.gnome.Mutter.DisplayConfig.GetCurrentState", vrr_parse_mutter, "gdbus", env_has("XDG_CURRENT_DESKTOP", "GNOME") },
        { "KDE kscreen-doctor -j", "kscreen-doctor -j", vrr_parse_kscreen, "kscreen-doctor", env_has("XDG_CURRENT_DESKTOP", "KDE") },
        { "sway get_outputs", "swaymsg -t get_outputs -r", vrr_parse_sway, "swaymsg", getenv("SWAYSOCK") != NULL },
        { "Hyprland monitors", "hyprctl monitors -j", vrr_parse_hypr, "hyprctl", getenv("HYPRLAND_INSTANCE_SIGNATURE") != NULL },
        { "COSMIC cosmic-randr list", "cosmic-randr list", vrr_parse_cosmic, "cosmic-randr", env_has("XDG_CURRENT_DESKTOP", "COSMIC") },
    };
    for (int i = 0; i < 5; i++) {
        if (!t[i].match) continue;
        *src = t[i].src;
        tried = 1;
        snprintf(raw, rawsz, "%s not run or silent", t[i].tool);
        if (!probe_run(t[i].cmd, 2)) { *why = "the desktop's tool gave no answer (missing, or the service is not there)"; continue; }
        r = t[i].parse(g_probe_buf);
        snprintf(raw, rawsz, "%s parsed %d", t[i].tool, r);
        if (r >= 0) return r;
        *why = "the desktop's tool answered but has no VRR field (older version?)";
    }
    if (!tried) {
        *src = "none";
        *why = getenv("WAYLAND_DISPLAY") ? "no known source for this compositor (only GNOME, KDE, sway, Hyprland, COSMIC and gamescope say)"
               : "X11 only says the monitor is capable (vrr_capable), not that it is on";
    }
    return r;
}
#else
static int vrr_detect(const char **why, const char **src, char *raw, size_t rawsz) {
    (void)raw; (void)rawsz;
    *src = "none";
    *why = "no way to tell on this platform";
    return -1;
}
#endif

/* Resolves --vrr once; the lines for renderer.log are kept and written by psp_window_report_modes (the host clears the report
 * after the window starts, so a line written here would be lost). */
static char g_vrr_lines[512];
static char g_hfps_why[256];
int psp_window_vrr(void) {
    static int res = -1;
    if (res >= 0) return res;
    const char *why = "", *src = "";
    char raw[200] = "";
    const int d = psp_render_vrr == 2 ? vrr_detect(&why, &src, raw, sizeof raw) : psp_render_vrr;
    res = d == 1;
    const char *l;
    char tmp[160];
    if (psp_render_vrr == 0) l = "vrr: off (--vrr off), the screen is treated as fixed refresh\n";
    else if (psp_render_vrr == 1) l = "vrr: on (--vrr on)\n";
    else if (d == 1) l = "vrr: on (auto: the screen is in variable refresh mode)\n";
    else if (d == 0) l = "vrr: off (auto: the screen is in fixed refresh mode)\n";
    else { snprintf(tmp, sizeof tmp, "vrr: off (auto: cannot tell, %s; --vrr on says it is)\n", why); l = tmp; }
    snprintf(g_vrr_lines, sizeof g_vrr_lines, "%s%s%s%s%s%s", l, psp_render_vrr == 2 ? "vrr source: " : "", src, raw[0] ? ", raw: " : "", raw, psp_render_vrr == 2 ? "\n" : "");
    snprintf(g_vrr_lines + strlen(g_vrr_lines), sizeof g_vrr_lines - strlen(g_vrr_lines), "%s", res ? "vrr: each guest frame is shown when it is ready and not repeated (high fps on: extras at the screen's maximum rate)\n" : "");
    return res;
}

void psp_window_report_modes(void) {
    psp_window_vrr();
    {
        const char *e = getenv("EMOTIONALSENSE_HIGH_FPS_RATE");
        SDL_DisplayMode dm;
        const char *gs = gamescope_how();
        char r[200];
        if (e && *e) snprintf(r, sizeof r, "%d Hz (EMOTIONALSENSE_HIGH_FPS_RATE)", atoi(e));
        else if (SDL_GetCurrentDisplayMode(0, &dm) == 0) snprintf(r, sizeof r, "%d Hz (SDL display mode of display 0, %dx%d, video driver %s)", dm.refresh_rate, dm.w, dm.h, SDL_GetCurrentVideoDriver());
        else snprintf(r, sizeof r, "unknown rate (SDL gave no display mode)");
        psp_report("display: %s; gamescope: %s%s\n", r, gs ? "yes, " : "no", gs ? gs : "");
    }
    psp_report("%s", g_vrr_lines);
    if (g_hfps_why[0]) psp_report("high fps: %s\n", g_hfps_why);
    for (int i = 0; i < SDL_NumJoysticks(); i++)     /* a report about buttons needs the controller */
        psp_report("controller %d: '%s' vid=%04x pid=%04x%s\n", i, SDL_JoystickNameForIndex(i), SDL_JoystickGetDeviceVendor(i),
                   SDL_JoystickGetDeviceProduct(i), SDL_IsGameController(i) ? "" : " (SDL has no mapping for it: the game cannot use it)");
}

/* --high-fps auto (psp_render_high_fps < 0): on when the screen's mode is above 62 Hz (or 50..62 Hz fixed, paced as 75). A
 * variable refresh screen above 62 Hz gets the extra frames at its maximum rate, as with "on". Resolved in the
 * window thread before the window exists, because high fps needs the Vulkan window (the direct present). */
static void hfps_resolve_auto(void) {
    const int menus = psp_render_high_fps == -2;
    int hz = 0;
    const char *e = getenv("EMOTIONALSENSE_HIGH_FPS_RATE");
    if (e && *e) hz = atoi(e);
    SDL_DisplayMode dm;
    if (hz <= 0 && SDL_GetCurrentDisplayMode(0, &dm) == 0) hz = dm.refresh_rate;
    const int vrr = psp_window_vrr();
    const char *why;
    int on = 0;
    if (hz <= 62 && (vrr || !(psp_render_high_fps_60 && hz >= 50))) why = "the screen's mode is 60 Hz or less, there is nothing to add";
    else on = 1;
    if (on) snprintf(g_hfps_why, sizeof g_hfps_why, "on (auto: %s refresh screen at %d Hz%s)", vrr ? "variable" : "fixed", hz, hz <= 62 ? ", paced as 75 Hz" : "");
    if (!on) { snprintf(g_hfps_why, sizeof g_hfps_why, "off (auto: %s, mode %d Hz)", why, hz); psp_render_high_fps_effects = 0; }
    psp_render_high_fps = on ? (menus ? 2 : 1) : 0;
    psp_render_high_fps_auto = on;
}

static int present_direct(void) {
    uint32_t snap_seq = 0;
    /* High fps (round 42): between two guest frames the same frame is drawn again with its movers shifted
     * (hfps.h), once per refresh of the screen. The pace is the screen's: its own vsync (FIFO) throttles
     * the present call, and for MAILBOX/IMMEDIATE and as a bound the period below, from the display mode
     * (EMOTIONALSENSE_HIGH_FPS_RATE=<hz> overrides it, for measuring). The guest is never waited for. */
    const int hf = psp_render_high_fps > 0;
    uint64_t period_us = 16667, t_due = 0, t_pub = 0;   /* t_due: when the next extra frame is due (a schedule, so wake-up overshoot does not slow the rate) */
    int hz = 60;
    psp_window_vrr();       /* resolves --vrr and says why in the log; the pacing below is the same on a VRR screen: FIFO holds the present to the screen's maximum rate */
    if (hf) {
        hz = hfps_screen_hz();
        period_us = 1000000u / (uint64_t)hz;
        psp_render_hfps_rate(hz);
        psp_log("window: high fps, screen %d Hz%s\n", hz, hz > 62 ? ", extra frames paced at it" : ": no extra frames (60 Hz screen)");
    }
    while (!atomic_load(&g_closed)) {
#ifdef __ANDROID__
        if (atomic_load(&g_paused)) {
            psp_render_direct_suspend();      /* the window and its surface go away with the activity */
            SDL_Delay(16);
            continue;
        }
#endif
        /* Present only when the guest produced a frame (or the window changed), so the screen rate
         * never paces the game; sleep on the condition until one of those happens. */
        const uint32_t cur = psp_display_seq();
        const int fresh = cur != snap_seq;
        const int refit = atomic_exchange(&g_refit, 0);
        if (hf && refit) {                    /* the window may have moved to another screen */
            const int nh = hfps_screen_hz();
            if (nh != hz) { hz = nh; period_us = 1000000u / (uint64_t)hz; psp_render_hfps_rate(hz); psp_log("window: high fps, screen now %d Hz\n", hz); }
        }
        if (atomic_exchange(&g_dirty, 0) || fresh || refit) {
            snap_seq = cur;
            if (psp_render_direct_present(refit | (fresh ? 2 : 0)) < 0) {
                /* no surface right now (just back from the background, a minimised window): later */
                if (refit) atomic_store(&g_refit, 1);
                atomic_store(&g_dirty, 1);
                SDL_Delay(20);
                continue;
            }
            if (hf) {
                /* a real frame takes the next refresh slot, the extras follow on the same grid (a MAILBOX screen
                 * shows no more than its rate) */
                const uint64_t now = psp_host_mono_us();
                t_due = (t_due > now ? t_due : now) + period_us;
                if (fresh) t_pub = psp_display_snap_us();
            }
            continue;
        }
        if (hf && psp_render_hfps_ready()) {
            uint64_t now = psp_host_mono_us();
            /* FIFO: the present call is held to the screen's refresh (two images), so the next frame goes at once and every
             * refresh gets one, at the screen's own cadence. Without that (MAILBOX, IMMEDIATE) a schedule at the display
             * rate keeps the loop from spinning. */
            if (!psp_render_present_paces() && now + 300 < t_due) {
                psp_display_wait_snapshot_us(snap_seq, t_due - 300 - now);
                continue;
            }
            if (t_pub && now - t_pub > 16683u) {  /* the next real frame is late: the screen already shows where it will be */
                t_due = now;
                psp_display_wait_snapshot_us(snap_seq, period_us);
                continue;
            }
            const int rc = psp_render_direct_present_extra(t_pub);
            t_due += period_us;
            now = psp_host_mono_us();
            if (now > t_due + period_us) t_due = now;      /* far behind (a stall): do not burst to catch up */
            if (rc == 0) continue;
        }
        /* Nothing moves in this frame (a gap between notes, the pause): on a FIFO swapchain show it again at the refresh anyway,
         * so the cadence stays the screen's. Costs one blit, no journal replay. */
        if (hf && hz > 62 && psp_render_present_paces() && !psp_window_overlay_needs_frame() && psp_render_direct_present(0) == 0) continue;
        psp_display_wait_snapshot(snap_seq, 100);
    }
    return 0;
}

static int present_main(void *arg) {
    (void)arg;
    SDL_Window *win = g_win;
    if (!strcmp(psp_render_current()->name, "null")) {
        /* Nothing is drawn: skip the SDL renderer and the per-frame texture copy/present (only the window's input loop runs). */
        atomic_store(&g_present_state, 1);
        while (!atomic_load(&g_closed)) SDL_Delay(16);
        return 0;
    }
    if (g_vk_window) {
        /* A Vulkan window: the renderer starts after the window and says whether it can present on it. */
        atomic_store(&g_present_state, 1);
        while (!atomic_load(&g_closed) && atomic_load(&g_direct_state) == 0) SDL_Delay(2);
        if (atomic_load(&g_closed)) return 0;
        if (atomic_load(&g_direct_state) > 0) return present_direct();
        psp_log("window: no direct present, using the SDL renderer\n");
    }
    const char *vsync = getenv("EMOTIONALSENSE_VSYNC");
    Uint32 rflags = SDL_RENDERER_ACCELERATED;
    if (!(vsync && vsync[0] == '0')) rflags |= SDL_RENDERER_PRESENTVSYNC;
    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, rflags);
    if (!ren) ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE);
    int tex_w = W, tex_h = H;
    psp_display_size(&tex_w, &tex_h);
    /* nearest unless the filter is linear (sharp makes its own linear middle texture) */
    SDL_Texture *tex = ren ? mk_tex(ren, tex_w, tex_h, SDL_TEXTUREACCESS_STREAMING, psp_present_filter == 2) : NULL;
    if (!tex) {
        psp_log("psprecomp: cannot open a window: %s\n", SDL_GetError());
        if (g_vk_window) atomic_store(&g_closed, 1);     /* the window was already reported open */
        else atomic_store(&g_present_state, -1);
        return 1;
    }
    SDL_RenderSetLogicalSize(ren, tex_w, tex_h);               /* keep the aspect, black bars */
    fit_scale(ren, tex_w, tex_h);
    atomic_store(&g_present_state, 1);

    uint32_t snap_seq = 0;
    FILE *tp = g_trace;
    while (!atomic_load(&g_closed)) {
#ifdef __ANDROID__
        if (atomic_load(&g_paused)) {
            SDL_Delay(16);
            continue;
        }
#endif
        if (atomic_exchange(&g_refit, 0)) fit_scale(ren, tex_w, tex_h);
        /* Present only when the guest produced a frame (or the window changed),
         * so the screen rate never paces the game. */
        uint32_t prev_seq = snap_seq;
        /* With an overlay the frame is copied straight onto the overlay's scratch buffer below (one
         * copy of 0.5 MB per presented frame less than keeping a clean g_px as well). */
        int fresh;
        if (g_overlay) {
            const uint32_t cur = psp_display_seq();
            fresh = !(cur & 1) && cur != snap_seq;
        } else {
            fresh = psp_display_snapshot(g_px, &snap_seq);
        }
        int dirty = atomic_exchange(&g_dirty, 0) || fresh;
        if (dirty) {
            int fw, fh;
            psp_display_size(&fw, &fh);
            if (fw != tex_w || fh != tex_h) {
                /* The frame size only changes when --internal-scale does. */
                SDL_Texture *nt = mk_tex(ren, fw, fh, SDL_TEXTUREACCESS_STREAMING, psp_present_filter == 2);
                if (nt) {
                    SDL_DestroyTexture(tex);
                    tex = nt;
                    tex_w = fw; tex_h = fh;
                    SDL_RenderSetLogicalSize(ren, fw, fh);
                    fit_scale(ren, fw, fh);
                }
            }
            SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
            SDL_RenderClear(ren);
            const uint32_t *src = g_px;
            if (g_overlay) {
                /* Draw on a copy of the newest frame: a redraw without a new frame would otherwise
                 * blend the overlay over its own previous result. */
                if (!g_px_ov) g_px_ov = (uint32_t *)malloc(sizeof g_px);
                if (g_px_ov) {
                    psp_display_copy_latest(g_px_ov, &snap_seq);
                    src = g_px_ov;      /* the overlay returns 0 when it left the frame as it was */
                    const uint64_t ov0 = psp_perf_on ? psp_host_mono_us() : 0;
                    const uint64_t ov_gen = g_overlay_gen && !psp_window_overlay_needs_frame() ? g_overlay_gen() : 0;
                    /* a shot with the layer path also draws the overlay the direct way on the same frame and logs how far apart they are */
                    static int chk_on = -1;
                    if (chk_on < 0) chk_on = getenv("EMOTIONALSENSE_OVERLAY_SHOT") != NULL;
                    if (chk_on && ov_gen && !chk_px) chk_px = (uint32_t *)malloc(sizeof g_px);
                    const int chk = chk_on && ov_gen && chk_px;
                    if (chk) memcpy(chk_px, g_px_ov, (size_t)tex_w * (size_t)tex_h * 4u);
                    const int ov_drew = ov_gen ? overlay_layer_apply(g_px_ov, tex_w, tex_h, ov_gen) : g_overlay(g_px_ov, tex_w, tex_h);
                    if (chk) {
                        g_overlay(chk_px, tex_w, tex_h);
                        unsigned long long nd = 0; int mx = 0;
                        for (size_t i = 0; i < (size_t)tex_w * (size_t)tex_h; i++) {
                            const uint32_t a = g_px_ov[i] | 0xFF000000u, b = chk_px[i] | 0xFF000000u;
                            if (a == b) continue;
                            nd++;
                            for (int sh = 0; sh < 24; sh += 8) { int d = (int)((a >> sh) & 255u) - (int)((b >> sh) & 255u); if (d < 0) d = -d; if (d > mx) mx = d; }
                        }
                        static unsigned long long chk_n; static int chk_max; static unsigned long long chk_px_n;
                        chk_n++; chk_px_n += nd; if (mx > chk_max) chk_max = mx;
                        if ((chk_n & 63) == 1) psp_log("overlay check: layer vs direct, frame %llu: %llu pixels differ, max %d (worst so far %d, %llu pixels over %llu frames)\n", chk_n, nd, mx, chk_max, chk_px_n, chk_n);
                    }
                    if (psp_perf_on) { psp_perf_add(PSP_PERF_OVERLAY_US, psp_host_mono_us() - ov0); psp_perf_count(PSP_PERF_OVERLAY_CALLS); }
                    if (ov_drew) {
                        /* EMOTIONALSENSE_OVERLAY_SHOT=<file.ppm>: keep the first
                         * overlaid frame (a test aid: the compositor is not
                         * capturable from a script). */
                        static int shot_done; const char *sp;
                        /* EMOTIONALSENSE_OVERLAY_SHOT_EVERY=N: instead of only the first, one overlaid frame
                         * every N vblanks, as <file>.<vblank>.ppm */
                        static unsigned long long last_slot = ~0ull;
                        const char *ev = getenv("EMOTIONALSENSE_OVERLAY_SHOT_EVERY");
                        const unsigned long long evn = ev ? strtoull(ev, NULL, 10) : 0;
                        const unsigned long long vbn = psp_display_vblanks();
                        char shotname[1100];
                        int take = 0;
                        sp = getenv("EMOTIONALSENSE_OVERLAY_SHOT");
                        if (sp && *sp) {
                            if (evn) {
                                if (vbn / evn != last_slot) {
                                    last_slot = vbn / evn;
                                    snprintf(shotname, sizeof shotname, "%s.%llu.ppm", sp, vbn);
                                    take = 1;
                                }
                            } else if (!shot_done) {
                                snprintf(shotname, sizeof shotname, "%s", sp);
                                take = 1;
                            }
                        }
                        if (take) {
                            FILE *f = fopen(shotname, "wb");
                            if (f) {
                                fprintf(f, "P6\n%d %d\n255\n", tex_w, tex_h);
                                for (int i = 0; i < tex_w * tex_h; i++) {
                                    uint32_t c = g_px_ov[i];
                                    unsigned char rgb[3] = { (unsigned char)c, (unsigned char)(c >> 8), (unsigned char)(c >> 16) };
                                    fwrite(rgb, 1, 3, f);
                                }
                                fclose(f);
                                shot_done = 1;
                            }
                        }
                    }
                } else {
                    psp_display_snapshot(g_px, &snap_seq);   /* no scratch buffer: show the frame without the overlay */
                }
            }
            SDL_UpdateTexture(tex, NULL, src, tex_w * 4);   /* 0xAABBGGRR == ABGR8888 */
            show_frame(ren, tex, tex_w, tex_h);
            uint64_t t_before = tp ? psp_host_mono_us() : 0;
            SDL_RenderPresent(ren);
            if (tp && fresh) {
                uint64_t t_after = psp_host_mono_us();
                fprintf(tp, "P %llu %llu %llu %u\n", (unsigned long long)t_before,
                        (unsigned long long)t_after,
                        (unsigned long long)psp_display_snap_us(),
                        (snap_seq - prev_seq) / 2 - 1);
                fflush(tp);
            }
        }
        /* Woken when the guest publishes a frame, or by the window thread when it sets g_dirty,
         * g_refit or g_closed (psp_display_wake); the timeout is only a safety net. */
        psp_display_wait_snapshot(snap_seq, 100);
    }
    if (g_mid) SDL_DestroyTexture(g_mid);
    g_mid = NULL;
    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    return 0;
}

/* Exclusive full screen at a rate the guest divides evenly into: the guest runs
 * at 59.94 Hz, so a 60 Hz mode repeats a frame about once in 17 s and a 120 Hz
 * mode shows every frame for exactly two refreshes, while 75 or 144 Hz
 * repeat frames unevenly. EMOTIONALSENSE_REFRESH = auto (60, else 120, else the
 * desktop mode) | 60 | 120 | native (the desktop mode, no mode change).
 * Windowed, the desktop's rate is whatever it is. Only a user who sets one of
 * those (auto, 60, 120) gets the exclusive mode; with none, or "native", full
 * screen is a borderless window over the desktop. Returns 1 if a mode was set. */
static int pick_refresh_mode(SDL_Window *win, SDL_DisplayMode *out) {
    const char *e = getenv("EMOTIONALSENSE_REFRESH");
    int want[2] = { 60, 120 }, n = 2;
    /* No rate chosen (or "native"): no mode change, full screen is borderless. */
    if (!e || !*e || !strcmp(e, "native")) return 0;
    if (e && !strcmp(e, "60"))  { want[0] = 60;  n = 1; }
    if (e && !strcmp(e, "120")) { want[0] = 120; n = 1; }
    int di = SDL_GetWindowDisplayIndex(win);
    SDL_DisplayMode desk;
    if (di < 0 || SDL_GetDesktopDisplayMode(di, &desk) != 0) return 0;
    int modes = SDL_GetNumDisplayModes(di);
    for (int k = 0; k < n; k++) {
        int best = -1, bd = 1 << 30;
        for (int i = 0; i < modes; i++) {
            SDL_DisplayMode m;
            if (SDL_GetDisplayMode(di, i, &m) != 0 || m.w != desk.w || m.h != desk.h) continue;
            int d = m.refresh_rate > want[k] ? m.refresh_rate - want[k] : want[k] - m.refresh_rate;
            if (d <= 1 && d < bd) { best = i; bd = d; }
        }
        if (best >= 0) { SDL_GetDisplayMode(di, best, out); return 1; }
    }
    return 0;
}

static int is_fullscreen(SDL_Window *win) {
    return (SDL_GetWindowFlags(win) & (SDL_WINDOW_FULLSCREEN | SDL_WINDOW_FULLSCREEN_DESKTOP)) != 0;
}

/* Where the last mode is remembered (a one-word file), or NULL. */
static char g_state_path[1024];
static int g_start_mode = -1;       /* -1 remember/auto, 0 window, 1 full screen */

void psp_window_set_state_file(const char *path) {
    snprintf(g_state_path, sizeof g_state_path, "%s", path ? path : "");
}
void psp_window_set_start_mode(int mode) { g_start_mode = mode; }

static void remember_fullscreen(int on) {
    if (!g_state_path[0]) return;
    FILE *f = fopen(g_state_path, "w");
    if (f) { fputs(on ? "fullscreen\n" : "window\n", f); fclose(f); }
}

/* gamescope (Steam Deck game mode) draws one full-screen surface and a window
 * there is pointless: start full screen unless told otherwise. */
static int on_gamescope(void) {
    const char *d = getenv("XDG_CURRENT_DESKTOP"), *sd = getenv("SteamDeck");
    return getenv("GAMESCOPE_WAYLAND_DISPLAY") || (sd && *sd && strcmp(sd, "0")) ||
           (d && strstr(d, "gamescope"));
}

static int want_fullscreen_at_start(void) {
    char b[16] = "";
    if (g_state_path[0]) {
        FILE *f = fopen(g_state_path, "r");
        if (f) { if (!fgets(b, sizeof b, f)) b[0] = 0; fclose(f); }
    }
    return psp_window_resolve_start_mode(g_start_mode, on_gamescope(), b);
}

/* Borderless full screen over the desktop: no mode change, the swapchain (the
 * SDL renderer here) follows the size event, textures are not touched. */
static void set_borderless(SDL_Window *win, int on) {
    SDL_SetWindowFullscreen(win, on ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
    remember_fullscreen(on);
}

/* Alt+Enter: window <-> borderless, always. */
static void toggle_borderless(SDL_Window *win) {
    int on = !is_fullscreen(win);
    set_borderless(win, on);
    SDL_DisplayMode d;
    if (on && SDL_GetDesktopDisplayMode(SDL_GetWindowDisplayIndex(win), &d) == 0)
        psp_log("window: borderless full screen %dx%d at %d Hz\n", d.w, d.h, d.refresh_rate);
    else if (!on) psp_log("window: windowed\n");
}

/* F11: window <-> full screen at the rate the user chose (exclusive 60/120 Hz
 * when EMOTIONALSENSE_REFRESH is auto/60/120, otherwise borderless). */
static void toggle_fullscreen(SDL_Window *win) {
    if (is_fullscreen(win)) {
        SDL_SetWindowFullscreen(win, 0);
        remember_fullscreen(0);
        psp_log("window: windowed\n");
        return;
    }
    SDL_DisplayMode m;
    if (pick_refresh_mode(win, &m) && SDL_SetWindowDisplayMode(win, &m) == 0 &&
        SDL_SetWindowFullscreen(win, SDL_WINDOW_FULLSCREEN) == 0) {
        remember_fullscreen(1);
        psp_log("window: exclusive full screen %dx%d at %d Hz\n", m.w, m.h, m.refresh_rate);
        return;
    }
    set_borderless(win, 1);
    SDL_DisplayMode d;
    if (SDL_GetDesktopDisplayMode(SDL_GetWindowDisplayIndex(win), &d) == 0)
        psp_log("window: borderless full screen %dx%d at %d Hz\n", d.w, d.h, d.refresh_rate);
}

#if defined(__linux__) && !defined(__ANDROID__)
/* Wayland window decorations: libdecor loads every plugin it finds, and its GTK one can only start on the main thread while the
 * window is made on this one, so it prints "Failed to load plugin 'libdecor-gtk.so'" and the cairo one takes over. Pointing
 * LIBDECOR_PLUGIN_DIR at a folder with a link to the cairo plugin alone gives the same result without the message. Nothing is
 * done if the variable is already set or no cairo plugin is found. */
static void hide_libdecor_gtk(void) {
    if (getenv("LIBDECOR_PLUGIN_DIR")) return;
    static const char *const dirs[] = {
        "/usr/lib/libdecor/plugins-1", "/usr/lib64/libdecor/plugins-1", "/usr/local/lib/libdecor/plugins-1",
        "/usr/lib/x86_64-linux-gnu/libdecor/plugins-1", "/usr/lib/aarch64-linux-gnu/libdecor/plugins-1",
        "/usr/lib/arm-linux-gnueabihf/libdecor/plugins-1", "/usr/lib/i386-linux-gnu/libdecor/plugins-1", NULL };
    char src[300] = "";
    for (int i = 0; dirs[i]; i++) {
        snprintf(src, sizeof src, "%s/libdecor-cairo.so", dirs[i]);
        if (access(src, R_OK) == 0) break;
        src[0] = 0;
    }
    if (!src[0]) return;
    char dir[300], link[340];
    const char *rt = getenv("XDG_RUNTIME_DIR");
    snprintf(dir, sizeof dir, "%s/emotionalsense-libdecor-%u", rt && *rt ? rt : "/tmp", (unsigned)getuid());
    mkdir(dir, 0700);
    snprintf(link, sizeof link, "%s/libdecor-cairo.so", dir);
    unlink(link);
    if (symlink(src, link) == 0) setenv("LIBDECOR_PLUGIN_DIR", dir, 0);
}
#endif

/* A window the shell made and keeps (round 36): psp_window_adopt() hands it over; the window thread then neither creates nor
 * destroys it, and psp_window_stop() waits for the thread, so the game can be unloaded afterwards. */
static SDL_Window *g_adopt;
static SDL_Thread *g_wthr;
void psp_window_adopt(void *sdl_window) { g_adopt = (SDL_Window *)sdl_window; }

static int window_main(void *arg) {
    (void)arg;
    /* Without this Windows reports a scaled size and blurs the nearest-neighbour
     * pixels; the hint is ignored off Windows. */
#ifdef SDL_HINT_WINDOWS_DPI_AWARENESS   /* SDL >= 2.24; older SDL2 (Ubuntu 22.04: 2.0.20) lacks it */
    SDL_SetHint(SDL_HINT_WINDOWS_DPI_AWARENESS, "permonitorv2");
#endif
    /* Positional face buttons: the bottom one is always the same button, whatever is
     * printed on it (a Nintendo pad would otherwise swap A/B and X/Y in SDL). Set before the
     * init; a value the user put in the environment stays. */
    SDL_SetHintWithPriority("SDL_GAMECONTROLLER_USE_BUTTON_LABELS", "0", SDL_HINT_DEFAULT);
    if (SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER) != 0) {
        psp_log("psprecomp: SDL_Init: %s\n", SDL_GetError());
        atomic_store(&g_closed, 1); atomic_store(&g_ready, -1);
        return 1;
    }
    if (g_scale <= 0) {
        /* A window smaller than the frame would downscale it by nearest and
         * lose pixels, so never go below the internal resolution. */
        SDL_Rect usable;
        int fw = W, fh = H;
        psp_display_size(&fw, &fh);
        g_scale = fw / W;
        if (SDL_GetDisplayUsableBounds(0, &usable) == 0) {
            int fit = usable.h * 7 / 10 / H;
            if (fit < 1) fit = 1;
            if (g_scale < fit) g_scale = fit;
            if (g_scale * H > usable.h) g_scale = usable.h / H;
            if (g_scale < 1) g_scale = 1;
        }
    }
    /* The direct present needs a Vulkan window (decided by the renderer's policy, before it starts);
     * if SDL cannot make one the window is an ordinary one and the SDL renderer shows the frame. */
    if (psp_render_high_fps < 0) hfps_resolve_auto();
    int want_vk = psp_render_direct_wanted();
#ifdef __ANDROID__
    SDL_Window *win = SDL_CreateWindow(g_title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                       W * g_scale, H * g_scale,
                                       SDL_WINDOW_FULLSCREEN | SDL_WINDOW_ALLOW_HIGHDPI | (want_vk ? SDL_WINDOW_VULKAN : 0));
    if (!win && want_vk) {
        psp_log("window: a Vulkan window could not be created (%s); using an ordinary one\n", SDL_GetError());
        want_vk = 0;
        win = SDL_CreateWindow(g_title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, W * g_scale, H * g_scale,
                               SDL_WINDOW_FULLSCREEN | SDL_WINDOW_ALLOW_HIGHDPI);
    }
#else
    const int start_fs = want_fullscreen_at_start();
    const Uint32 wflags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | (start_fs ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
    SDL_Window *win = g_adopt ? g_adopt : SDL_CreateWindow(g_title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                       W * g_scale, H * g_scale, wflags | (want_vk ? SDL_WINDOW_VULKAN : 0));
    if (g_adopt) want_vk = (SDL_GetWindowFlags(win) & SDL_WINDOW_VULKAN) != 0;
    if (g_adopt) {   /* the shell made it plain: the host's start mode, title and icon apply as they would to a window of its own */
        if (is_fullscreen(win) != start_fs) SDL_SetWindowFullscreen(win, start_fs ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0);
        SDL_SetWindowTitle(win, g_title);
    }
    if (!win && want_vk) {
        psp_log("window: a Vulkan window could not be created (%s); using an ordinary one\n", SDL_GetError());
        want_vk = 0;
        win = SDL_CreateWindow(g_title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, W * g_scale, H * g_scale, wflags);
    }
    if (win && g_icon) {
        SDL_Surface *is = SDL_CreateRGBSurfaceWithFormatFrom(g_icon, g_icon_w, g_icon_h, 32, g_icon_w * 4,
                                                             SDL_PIXELFORMAT_RGBA32);
        if (is) { SDL_SetWindowIcon(win, is); SDL_FreeSurface(is); }
    }
#endif
    g_win = win;
    g_vk_window = win && want_vk;
    atomic_store(&g_direct_state, 0);
    if (g_vk_window) {
        /* No SDL renderer to ask: the drawable size comes from the Vulkan side of the window. */
        int dw = 0, dh = 0;
        SDL_Vulkan_GetDrawableSize(win, &dw, &dh);
        atomic_store(&g_win_h, dh);
        atomic_store(&g_win_w, dw);
    }
    if (win) {
        SDL_DisplayMode dm;
        if (SDL_GetDesktopDisplayMode(SDL_GetWindowDisplayIndex(win), &dm) == 0) { atomic_store(&g_desk_h, dm.h); atomic_store(&g_desk_w, dm.w); }
        /* A window that starts full screen is not at its final size yet (the compositor sizes it a moment later): the
         * auto scale reads the output's height then, not the initial window's. */
        atomic_store(&g_start_fs, (SDL_GetWindowFlags(win) & (SDL_WINDOW_FULLSCREEN | SDL_WINDOW_FULLSCREEN_DESKTOP)) != 0);
    }
    if (win && getenv("EMOTIONALSENSE_TRACE_MODES")) {
        int di = SDL_GetWindowDisplayIndex(win);
        SDL_DisplayMode d, p;
        SDL_GetDesktopDisplayMode(di, &d);
        psp_log("window: display %d, desktop %dx%d at %d Hz; modes:", di, d.w, d.h, d.refresh_rate);
        for (int i = 0; i < SDL_GetNumDisplayModes(di); i++)
            if (SDL_GetDisplayMode(di, i, &p) == 0 && p.w == d.w && p.h == d.h) psp_log(" %d", p.refresh_rate);
        psp_log("\n");
        if (pick_refresh_mode(win, &p)) psp_log("window: refresh option picks %d Hz\n", p.refresh_rate);
        else psp_log("window: refresh option keeps the desktop mode\n");
    }
    if (!win) {
        psp_log("psprecomp: cannot open a window: %s\n", SDL_GetError());
        atomic_store(&g_closed, 1); atomic_store(&g_ready, -1);
        return 1;
    }
    /* EMOTIONALSENSE_TRACE_PRESENT=<file>: one line per presented frame,
     * "P <before-present us> <after-present us> <snapshot copied us> <snapshots
     * skipped>", and "G <us> <gap us>" whenever the input loop did not poll
     * for more than 3 ms. Times are host monotonic microseconds. */
    {
        const char *f = getenv("EMOTIONALSENSE_TRACE_PRESENT");
        if (f && *f) g_trace = fopen(f, "w");
    }
    /* The renderer lives on a thread of its own: SDL_RenderPresent blocks until
     * the monitor's next refresh, and the thread that reads the buttons must
     * not wait for that (the guest would read buttons up to one refresh old). */
    SDL_Thread *pt = SDL_CreateThread(present_main, "psp_present", NULL);
    if (!pt) { atomic_store(&g_closed, 1); atomic_store(&g_ready, -1); return 1; }
    while (atomic_load(&g_present_state) == 0) SDL_Delay(1);
    if (atomic_load(&g_present_state) < 0) {
        atomic_store(&g_closed, 1); atomic_store(&g_ready, -1);
        SDL_WaitThread(pt, NULL);
        return 1;
    }
    atomic_store(&g_ready, 1);

    SDL_GameController *gcs[MAX_PADS] = { NULL };
    uint64_t last_poll_us = 0;
    while (!atomic_load(&g_closed)) {
        if (g_trace) {
            uint64_t n = psp_host_mono_us();
            if (last_poll_us && n - last_poll_us > 3000) fprintf(g_trace, "G %llu %llu\n",
                (unsigned long long)n, (unsigned long long)(n - last_poll_us));
            last_poll_us = n;
        }
        /* EMOTIONALSENSE_TEST_ALTENTER="ms,ms,...": synthesise Alt+Enter that many
         * ms after the loop starts (there is no way to type into a headless
         * test run). It goes through the same event branch as the keyboard. */
        {
            static const char *list; static Uint32 t0; static int init;
            if (!init) { init = 1; list = getenv("EMOTIONALSENSE_TEST_ALTENTER"); t0 = SDL_GetTicks(); }
            if (list && *list && SDL_GetTicks() - t0 >= (Uint32)strtoul(list, NULL, 10)) {
                SDL_Event k;
                SDL_zero(k);
                k.type = SDL_KEYDOWN; k.key.state = SDL_PRESSED;
                k.key.keysym.sym = SDLK_RETURN; k.key.keysym.scancode = SDL_SCANCODE_RETURN;
                k.key.keysym.mod = KMOD_LALT;
                SDL_PushEvent(&k);
                while (*list && *list != ',') list++;
                if (*list == ',') list++;
            }
        }
        {   /* EMOTIONALSENSE_TEST_CAPTURE_KEY=<name>: press that key once when the host starts waiting for one (headless proof of the capture path) */
            static int was; static const char *nm;
            if (!nm) nm = getenv("EMOTIONALSENSE_TEST_CAPTURE_KEY");
            const int cap = atomic_load(&g_capture);
            if (cap && !was && nm && *nm) {
                SDL_Event k;
                SDL_zero(k);
                k.type = SDL_KEYDOWN; k.key.state = SDL_PRESSED;
                k.key.keysym.sym = SDL_GetKeyFromName(nm);
                k.key.keysym.scancode = SDL_GetScancodeFromKey(k.key.keysym.sym);
                SDL_PushEvent(&k);
            }
            was = cap;
        }
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            switch (ev.type) {
            case SDL_QUIT: atomic_store(&g_closed, 1); psp_display_wake(); break;
#ifdef __ANDROID__
            case SDL_APP_WILLENTERBACKGROUND:
                atomic_store(&g_paused, 1);
                psp_display_wake();
                break;
            case SDL_APP_DIDENTERFOREGROUND:
                atomic_store(&g_paused, 0);
                atomic_store(&g_refit, 1);
                atomic_store(&g_dirty, 1);
                psp_display_wake();
                break;
            case SDL_APP_TERMINATING:
                atomic_store(&g_closed, 1);
                psp_display_wake();
                break;
#endif
            case SDL_WINDOWEVENT:
                if (ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED ||
                    ev.window.event == SDL_WINDOWEVENT_EXPOSED) {
                    if (ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                        atomic_store(&g_refit, 1);
                        if (getenv("EMOTIONALSENSE_TRACE_MODES"))
                            psp_log("window: size %dx%d%s\n", ev.window.data1, ev.window.data2,
                                    is_fullscreen(win) ? " (full screen)" : " (window)");
                    }
                    atomic_store(&g_dirty, 1);
                    psp_display_wake();
                }
                break;
            case SDL_CONTROLLERDEVICEADDED:
                if (host_input_enabled())
                    for (int i = 0; i < MAX_PADS; i++)
                        if (!gcs[i]) {
                            gcs[i] = SDL_GameControllerOpen(ev.cdevice.which);
                            if (gcs[i])     /* always: a report about buttons needs the controller */
                                psp_log("pad: opened '%s' type=%d vid=%04x pid=%04x kind=%d\n",
                                        SDL_GameControllerName(gcs[i]), (int)SDL_GameControllerGetType(gcs[i]),
                                        SDL_GameControllerGetVendor(gcs[i]), SDL_GameControllerGetProduct(gcs[i]),
                                        pad_kind(gcs[i]));
                            break;
                        }
                break;
            case SDL_CONTROLLERDEVICEREMOVED:
                for (int i = 0; i < MAX_PADS; i++)
                    if (gcs[i] && SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(gcs[i])) == ev.cdevice.which) {
                        SDL_GameControllerClose(gcs[i]); gcs[i] = NULL;
                    }
                break;
            case SDL_KEYDOWN:
                if (atomic_load(&g_capture)) {      /* the key goes to the host's dialog, nothing else */
                    if (!ev.key.repeat && !atomic_load(&g_cap_sc)) { atomic_store(&g_cap_sc, (int)ev.key.keysym.scancode); g_cap_held = (int)ev.key.keysym.scancode; }
                } else if (ev.key.keysym.sym == SDLK_ESCAPE) {
                    if (!ev.key.repeat) escape_press();
                } else if (ev.key.keysym.sym == SDLK_F11 && !ev.key.repeat) {
                    toggle_fullscreen(win);
                } else if ((ev.key.keysym.sym == SDLK_RETURN || ev.key.keysym.sym == SDLK_KP_ENTER) &&
                           (ev.key.keysym.mod & KMOD_ALT) && !ev.key.repeat) {
                    toggle_borderless(win);
                } else if (ev.key.keysym.sym == SDLK_F9) {
                    psp_ge_dump_stats(psp_log_stream());
                    psp_hle_dump_counts(psp_log_stream(), 40);
                } else if (ev.key.keysym.sym == SDLK_F12) {
                    const char *dir = getenv("EMOTIONALSENSE_SHOT_DIR");
                    char path[512];
                    snprintf(path, sizeof path, "%s/f12_%llu.ppm",
                             dir ? dir : psp_host_temp_dir(),
                             (unsigned long long)psp_display_vblanks());
                    psp_display_capture(path);
                    psp_log("window: captured %s\n", path);
                }
                break;
            }
        }
        uint8_t ax = 128, ay = 128;
        uint32_t bp = 0, bk = 0, trig = 0;
        int moved = 0;
        if (host_input_enabled()) {
            static uint32_t held[MAX_PADS];
            for (int i = 0; i < MAX_PADS; i++) {
                if (!gcs[i]) { held[i] = 0; continue; }
                uint32_t t = 0;
                const uint32_t pressed = pad_pressed(gcs[i]), fresh = pressed & ~held[i];
                held[i] = pressed;
                if (atomic_load(&g_pad_capture)) {      /* the button goes to the host's dialog, nothing else */
                    for (int k = 0; k < PS_COUNT && !atomic_load(&g_pad_cap); k++)
                        if (fresh & (1u << k)) atomic_store(&g_pad_cap, k + 1);
                    continue;
                }
                const uint32_t b = pad(gcs[i], pressed, &ax, &ay, &t, &moved);
                bp |= b; trig |= t;
                if (b || t) atomic_store(&g_pad_kind, pad_kind(gcs[i]));   /* the last one to press */
            }
            const int focus = (SDL_GetWindowFlags(win) & SDL_WINDOW_INPUT_FOCUS) != 0;
            shift_shortcuts(focus);
            if (focus) {
                int sd = 0;
                bk = keyboard(&sd, &trig, 1);
                if (!moved && sd) ax = sd > 0 ? 255 : 0;
            }
        } else if (getenv("EMOTIONALSENSE_TEST_KEYS")) {
            int sd = 0;
            bk = keyboard(&sd, &trig, 0);
        }
        uint32_t tb = atomic_load_explicit(&g_touch_buttons, memory_order_relaxed);
        uint32_t tt = atomic_load_explicit(&g_touch_triggers, memory_order_relaxed);
        uint8_t tlx = (uint8_t)atomic_load_explicit(&g_touch_lx, memory_order_relaxed);
        uint8_t tly = (uint8_t)atomic_load_explicit(&g_touch_ly, memory_order_relaxed);
        if (tlx != 128) { ax = tlx; moved = 1; }
        if (tly != 128) { ay = tly; moved = 1; }
        psp_ctrl_set_ex(bp | bk | tb, ax, ay, trig | tt, moved);
        static int in_trace = -1;
        if (in_trace < 0) in_trace = getenv("EMOTIONALSENSE_TRACE_INPUT") != NULL;
        if (in_trace) {
            static uint32_t l_b; static uint8_t l_ax = 128, l_ay = 128;
            if ((bp | bk) != l_b || ax != l_ax || ay != l_ay) {
                psp_log("input[%llu]: pad=%04X kbd=%04X ax=%u ay=%u\n",
                        (unsigned long long)psp_display_vblanks(), bp, bk, ax, ay);
                l_b = bp | bk; l_ax = ax; l_ay = ay;
            }
        }
        SDL_Delay(1);
    }
    shift_shortcuts(0);
    atomic_store(&g_closed, 1);
    psp_display_wake();
    SDL_WaitThread(pt, NULL);
    free(g_px_ov); g_px_ov = NULL; free(chk_px); chk_px = NULL; free(g_lay); g_lay = NULL; g_lay_w = g_lay_h = 0;   /* a shell runs the game again in this process */
    for (int i = 0; i < MAX_PADS; i++) if (gcs[i]) SDL_GameControllerClose(gcs[i]);
    if (g_adopt) SDL_QuitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER);   /* the shell keeps its own reference and the window */
    else SDL_DestroyWindow(win);
    return 0;
}

int psp_window_start(const char *title, int scale) {
    if (title) g_title = title;
    g_scale = scale;
    atomic_store(&g_closed, 0);
    atomic_store(&g_ready, 0);
#if defined(__linux__) && !defined(__ANDROID__)
    hide_libdecor_gtk();    /* before the thread that starts SDL's video */
#endif
    SDL_Thread *t = SDL_CreateThread(window_main, "psp_window", NULL);
    if (!t) return -1;
    g_wthr = t;   /* always join: an unadopted window's present/input threads must end before the game library is unloaded */
    while (atomic_load(&g_ready) == 0) SDL_Delay(1);  /* the window exists, or failed */
    return atomic_load(&g_ready) == 1 ? 0 : -1;
}

int psp_window_closed(void) { return atomic_load(&g_closed) != 0; }

/* Closes the window's threads (the present thread goes with the window thread) and returns the adopted window to its owner. */
void psp_window_stop(void) {
    atomic_store(&g_closed, 1);
    psp_display_wake();
    if (g_wthr) { SDL_WaitThread(g_wthr, NULL); g_wthr = NULL; }
}

void psp_window_request_close(void) { atomic_store(&g_closed, 1); psp_display_wake(); }
int psp_window_take_escape(void) { return atomic_exchange(&g_esc, 0); }
void psp_window_set_overlay(psp_overlay_fn fn) { g_overlay = fn; }
int psp_window_overlay_apply(uint32_t *px, int w, int h) { return g_overlay ? g_overlay(px, w, h) : 0; }
void psp_window_set_overlay_needs_frame(psp_overlay_needs_fn fn) { g_overlay_needs = fn; }
int psp_window_overlay_needs_frame(void) { return g_overlay_needs ? g_overlay_needs() : 0; }
void psp_window_set_overlay_rects(psp_overlay_rects_fn fn) { g_overlay_rects = fn; }
int psp_window_overlay_rects(int (*r)[4], int max) { return g_overlay_rects ? g_overlay_rects(r, max) : 0; }
void psp_window_set_overlay_gen(psp_overlay_gen_fn fn) { g_overlay_gen = fn; }
uint64_t psp_window_overlay_gen(void) { return g_overlay_gen ? g_overlay_gen() : 0; }

int psp_window_vk_flagged(void) { return g_vk_window; }
const char *psp_window_vk_error(void) { return g_vk_err[0] ? g_vk_err : "no error"; }

int psp_window_vk_extensions(const char **names, unsigned *n) {
    unsigned c = 0;
    if (!g_vk_window || !g_win) return -1;
    if (!SDL_Vulkan_GetInstanceExtensions(g_win, &c, NULL) || c > *n ||
        !SDL_Vulkan_GetInstanceExtensions(g_win, &c, names)) {
        snprintf(g_vk_err, sizeof g_vk_err, "%s", SDL_GetError());
        return -1;
    }
    *n = c;
    return 0;
}

int psp_window_vk_surface(void *inst, uint64_t *surf) {
    VkSurfaceKHR s = 0;
    if (!g_vk_window || !g_win) return -1;
    if (!SDL_Vulkan_CreateSurface(g_win, (VkInstance)inst, &s)) {
        snprintf(g_vk_err, sizeof g_vk_err, "%s", SDL_GetError());
        return -1;
    }
    *surf = (uint64_t)(uintptr_t)s;
    return 0;
}

void psp_window_vk_drawable(int *w, int *h) {
    *w = *h = 0;
    if (g_vk_window && g_win) SDL_Vulkan_GetDrawableSize(g_win, w, h);
}

void psp_window_direct_state(int state) { atomic_store(&g_direct_state, state); }

/* Height the picture is shown at, for --internal-scale auto. Under gamescope a
 * window is stretched by the compositor to its output, so the output's height
 * (the desktop mode) counts, not the window's. */
int psp_window_height(void) {
    int h = atomic_load(&g_win_h), d = atomic_load(&g_desk_h);
    return ((on_gamescope() || atomic_load(&g_start_fs)) && d > h) ? d : h;
}

/* The size the picture will have, the same rule as psp_window_height, for the native resolution. */
int psp_window_output_size(int *w, int *h) {
    int ww = atomic_load(&g_win_w), wh = atomic_load(&g_win_h), dw = atomic_load(&g_desk_w), dh = atomic_load(&g_desk_h);
    if ((on_gamescope() || atomic_load(&g_start_fs)) && dh > wh) { ww = dw; wh = dh; }
    *w = ww; *h = wh;
    return ww > 0 && wh > 0;
}

void psp_window_set_touch_state(uint32_t buttons, uint8_t lx, uint8_t ly, uint32_t triggers) {
    atomic_store_explicit(&g_touch_buttons, buttons, memory_order_relaxed);
    atomic_store_explicit(&g_touch_lx, (int)lx, memory_order_relaxed);
    atomic_store_explicit(&g_touch_ly, (int)ly, memory_order_relaxed);
    atomic_store_explicit(&g_touch_triggers, triggers, memory_order_relaxed);
}

#else

/* ponytail: no window without Win32 or SDL2 (configure with
 * -DPSPRECOMP_SDL2=ON). */
void psp_window_set_state_file(const char *path) { (void)path; }
void psp_window_set_start_mode(int mode) { (void)mode; }
void psp_window_set_icon(const unsigned char *rgba, int w, int h) { (void)rgba; (void)w; (void)h; }
int psp_window_start(const char *title, int scale) { (void)title; (void)scale; return -1; }
int psp_window_closed(void) { return 0; }
void psp_window_adopt(void *w) { (void)w; }
void psp_window_stop(void) {}
void psp_window_request_close(void) {}
int psp_window_take_escape(void) { return 0; }
int psp_window_set_key(const char *a, const char *k) { (void)a; (void)k; return -1; }
void psp_window_keymap_reset(void) {}
int psp_window_key_name(const char *a, char *b, size_t n) { (void)a; if (n) b[0] = 0; return -1; }
const char *psp_window_action_name(int i) { (void)i; return NULL; }
int psp_window_set_default_key(const char *a, const char *k) { (void)a; (void)k; return -1; }
int psp_window_set_keymap(const char *s) { (void)s; return 0; }
int psp_window_get_keymap(char *b, size_t n) { if (n) b[0] = 0; return 0; }
void psp_window_set_menu_keys(int confirm) { (void)confirm; }
void psp_window_capture(int on) { (void)on; }
int psp_window_capture_key(char *b, size_t n) { (void)b; (void)n; return 0; }
int psp_window_set_pad_button(const char *a, const char *b) { (void)a; (void)b; return -1; }
void psp_window_padmap_reset(void) {}
int psp_window_pad_button_name(const char *a, char *b, size_t n) { (void)a; if (n) b[0] = 0; return -1; }
int psp_window_pad_face(int pos) { (void)pos; return -1; }
void psp_window_pad_capture(int on) { (void)on; }
int psp_window_pad_capture_name(char *b, size_t n) { (void)b; (void)n; return 0; }
uint32_t psp_window_padmap_bits(uint32_t p, uint32_t *t) { (void)p; (void)t; return 0; }
uint32_t psp_window_keymap_bits(const uint8_t *k, int a, int *s, uint32_t *t) { (void)k; (void)a; (void)t; if (s) *s = 0; return 0; }
void psp_window_set_overlay(psp_overlay_fn fn) { (void)fn; }
int psp_window_overlay_apply(uint32_t *px, int w, int h) { (void)px; (void)w; (void)h; return 0; }

int psp_window_height(void) { return 0; }
int psp_window_output_size(int *w, int *h) { *w = *h = 0; return 0; }
int psp_window_vrr(void) { return 0; }
void psp_window_report_modes(void) {}
int psp_window_pad_kind(void) { return 0; }
void psp_window_set_overlay_needs_frame(psp_overlay_needs_fn fn) { (void)fn; }
int psp_window_overlay_needs_frame(void) { return 0; }
void psp_window_set_overlay_rects(psp_overlay_rects_fn fn) { (void)fn; }
int psp_window_overlay_rects(int (*r)[4], int max) { (void)r; (void)max; return 0; }
void psp_window_set_overlay_gen(psp_overlay_gen_fn fn) { (void)fn; }
uint64_t psp_window_overlay_gen(void) { return 0; }
int psp_window_vk_flagged(void) { return 0; }
int psp_window_vk_extensions(const char **names, unsigned *n) { (void)names; (void)n; return -1; }
const char *psp_window_vk_error(void) { return "this window is not an SDL window"; }
int psp_window_vk_surface(void *inst, uint64_t *surf) { (void)inst; (void)surf; return -1; }
void psp_window_vk_drawable(int *w, int *h) { *w = 0; *h = 0; }
void psp_window_direct_state(int state) { (void)state; }
void psp_window_set_touch_state(uint32_t buttons, uint8_t lx, uint8_t ly, uint32_t triggers) {
    (void)buttons; (void)lx; (void)ly; (void)triggers;
}

#endif

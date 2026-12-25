/* psprecomp -- a window to play in.
 *
 * Shows the PSP display, scaled, and turns the keyboard and the first game
 * controller into sceCtrl input. It runs on a host thread of its own and
 * reads the game's front buffer on a 60 Hz timer, so it never waits on the
 * game and the game never waits on it.
 *
 *   Keyboard            Controller (XInput)     PSP
 *   arrows              d-pad                   d-pad
 *   (none)              left stick              analog stick
 *   Z                   A                       Cross
 *   X                   B                       Circle
 *   A                   X                       Square
 *   S                   Y                       Triangle
 *   Q / W               LB, LT / RB, RT         L / R
 *   Enter               Start                   Start
 *   Backspace           Back                    Select
 *   Alt+Enter                                   borderless full screen <-> window
 *   F11                                         full screen at the chosen rate <-> window
 *   F9                                          dump GE/HLE census
 *   F12                                         capture a PPM (EMOTIONALSENSE_SHOT_DIR)
 *
 * SDL2 on Linux, Win32 + GDI + XInput on Windows. */
#ifndef PSPRECOMP_WINDOW_H
#define PSPRECOMP_WINDOW_H

#include <stddef.h>
#include <stdint.h>

/* The window's icon, RGBA8888 (w*h*4 bytes, copied). Call before
 * psp_window_start; without it the system's default icon is used. */
void psp_window_set_icon(const unsigned char *rgba, int w, int h);

/* Open the window, `scale` times the PSP's 480x272, or with `scale` 0 as
 * large as fits the screen. Returns 0 if it opened. */
int psp_window_start(const char *title, int scale);

/* Full screen: Alt+Enter always toggles a borderless window over the desktop
 * (SDL_WINDOW_FULLSCREEN_DESKTOP); F11 does the same unless the user chose a
 * rate (EMOTIONALSENSE_REFRESH=auto|60|120), then it is exclusive at 60/120 Hz.
 * Call before psp_window_start. `mode`: 1 start in full screen, 0 in a window,
 * -1 (default) the remembered mode, else full screen under gamescope / on a
 * Steam Deck. The file (one word) holds the last mode; NULL/"" = not kept. */
void psp_window_set_start_mode(int mode);
void psp_window_set_state_file(const char *path);

/* The start-mode decision (1 full screen, 0 window): `explicit_mode` -1 none /
 * 0 / 1; `gamescope` nonzero in a gamescope session; `remembered` the saved
 * word or NULL. Explicit wins; gamescope then full screen; else remembered. */
int psp_window_resolve_start_mode(int explicit_mode, int gamescope, const char *remembered);

/* Nonzero once the user has closed the window. */
int psp_window_closed(void);

/* Shell mode (round 36, desktop SDL only): use a window the caller made (SDL_Window*, created with SDL_WINDOW_VULKAN for the
 * Vulkan present) instead of creating one; the window is never destroyed here. psp_window_adopt before psp_window_start,
 * psp_window_stop at the end: closes the window threads and waits for them, so the code can be unloaded. */
void psp_window_adopt(void *sdl_window);
void psp_window_stop(void);

/* Close it from the host (the game's own exit). */
void psp_window_request_close(void);

/* Escape: how many times it was pressed since the last call (and cleared). The
 * game never sees it as a button; a host feature may use it as "back". */
int psp_window_take_escape(void);

/* Fixed menu keys. A host that knows where the game is calls this every frame: `confirm` is the PSP button (cross 0x4000 or
 * circle 0x2000, before the face swap) that confirms in a menu, 0 during a song. Add START (0x0008) where Enter may also be
 * START, that is, where the two do not mean different things. In a menu the player's keyboard map is
 * ignored: arrows = d-pad, Enter = confirm, Escape = the other one, Left/Right Shift = L/R, Tab = triangle, Ctrl = square,
 * Backspace = SELECT. During a song the player's map applies and Escape is START. Never called: the map applies everywhere. */
void psp_window_set_menu_keys(int confirm);
#define PSP_MENU_CALIBRATING 0x10000   /* added to `confirm`: Space is square (a tap) and Escape only counts in take_escape */
uint32_t psp_window_menu_bits(const uint8_t *ks, int alt, uint32_t confirm);
#define PSP_PAD_KIND_KEYBOARD 5   /* psp_window_pad_kind: the keyboard was used last */

/* A host overlay drawn over the presented frame (menus of the host, not of the
 * game). `fn` runs on the present thread for every presented frame with the
 * frame's RGBA8 pixels (0xAABBGGRR) in a scratch copy, `w`x`h` (480x272 times
 * the internal scale); it only has to draw when it has something to show.
 * `active` says whether it has: when it returns 0 the frame is shown as is. */
typedef int (*psp_overlay_fn)(uint32_t *px, int w, int h);
void psp_window_set_overlay(psp_overlay_fn fn);
/* Run the overlay on a frame the caller owns (a test aid: EMOTIONALSENSE_SHOT_OVERLAY=1 makes the
 * captures carry the overlay). Returns what the overlay returned, 0 without an overlay. */
int psp_window_overlay_apply(uint32_t *px, int w, int h);

/* An overlay that reads the frame it draws on (it patches what the game drew) says so here: while
 * it returns nonzero the direct present (below) reads the frame back for it. Overlays that only draw
 * over the frame need no such help. */
typedef int (*psp_overlay_needs_fn)(void);
void psp_window_set_overlay_needs_frame(psp_overlay_needs_fn fn);
int psp_window_overlay_needs_frame(void);

/* An overlay that reads the frame, or one that is redrawn often, usually touches a few small places. It can say where: `fn` fills `r`
 * (up to `max` rectangles of x0, y0, x1, y1, exclusive ends, in 480x272 frame units) and returns how
 * many, or 0 for "anywhere" (the whole frame is read, as without this). The direct present then reads
 * only those rectangles from the GPU and shows the overlay's result only inside them (the layer is
 * transparent elsewhere); the overlay must neither read nor write outside them, and sees zero pixels
 * there. Called on the present thread, each time the overlay is drawn. An overlay that does not read
 * the frame is drawn over black and over white inside the rectangles only. */
typedef int (*psp_overlay_rects_fn)(int (*r)[4], int max);
void psp_window_set_overlay_rects(psp_overlay_rects_fn fn);
int psp_window_overlay_rects(int (*r)[4], int max);

/* An overlay whose picture changes rarely says so: `fn` returns a number that changes whenever what
 * the overlay would draw changes (a dialog opened, a row picked), and the same number while it does
 * not. 0 means "unknown, may differ every frame" (the default, and what to return while something
 * animates). With the same nonzero number as at the last presented frame, and no frame to read for it
 * (needs_frame above is 0), the Vulkan direct present keeps the layer it already uploaded and does not
 * call the overlay at all. Called on the present thread, once per presented frame. */
typedef uint64_t (*psp_overlay_gen_fn)(void);
void psp_window_set_overlay_gen(psp_overlay_gen_fn fn);
uint64_t psp_window_overlay_gen(void);

/* Drawable height in pixels, or 0 when there is no window. */
int psp_window_height(void);
void psp_window_report_modes(void);        /* writes the vrr and (auto) high fps decisions into the renderer report; call after psp_report_clear */
int psp_window_vrr(void);                     /* 1 if the screen is (or --vrr on says it is) a variable refresh one; resolves once and reports why */
int psp_window_output_size(int *w, int *h);   /* the final size of the picture (full screen: the output's), 0 if unknown */

/* Direct present (Vulkan renderer, round 38d). The window can be created as a Vulkan window; the
 * renderer then makes its own surface and swapchain on it and the presenter thread asks it to show
 * each frame (psp_render_direct_present), so the frame never goes through host memory. Whether the
 * window is one is decided before it exists (psp_render_direct_wanted); the renderer reports back
 * with psp_window_direct_state: 1 it is attached, -1 it is not (the window then falls back to the
 * SDL renderer). */
int psp_window_vk_flagged(void);                                 /* the window is a Vulkan window */
int psp_window_vk_extensions(const char **names, unsigned *n);   /* in: room, out: count; 0 on success */
const char *psp_window_vk_error(void);
int psp_window_vk_surface(void *vk_instance, uint64_t *vk_surface);   /* 0 on success */
void psp_window_vk_drawable(int *w, int *h);
void psp_window_direct_state(int state);

/* The kind of controller that last pressed something, for a host that names the
 * buttons: 0 none yet, 1 Xbox, 2 PlayStation, 3 Switch, 4 Steam Deck. XInput (Windows)
 * is always 1. The keyboard never changes it. */
int psp_window_pad_kind(void);

/* Keyboard map (SDL window only; the others refuse). Actions: up down left right cross circle
 * square triangle l r start select stick_left stick_right trigger_left trigger_right stick_spin
 * (the stick turning while the key is held; on either Shift, both count unless the other has an action). One key
 * per action, named as SDL names it for the player's layout ("z", "Return", "Left"); "none"
 * (triggers and stick_spin only) = unbound. A key another action holds swaps with it. Escape, F9, F11 and F12
 * are reserved. Default: arrows, Z X A S, Q W, Return, Backspace, E/R stick, no triggers, no spin. */
int psp_window_set_key(const char *action, const char *key);   /* 0, -1 unknown, -2 reserved */
void psp_window_keymap_reset(void);
int psp_window_set_default_key(const char *action, const char *key);   /* another default for this game, after the window; reset to apply */
int psp_window_key_name(const char *action, char *buf, size_t n);
const char *psp_window_action_name(int i);                       /* 0..16, NULL after */
int psp_window_set_keymap(const char *spec);   /* "cross=z,circle=x" over the default; returns the refused pairs */
int psp_window_get_keymap(char *buf, size_t n);   /* only what differs from the default; -1 if buf is small */
void psp_window_capture(int on);               /* on: the next key goes to psp_window_capture_key, not the game */
int psp_window_capture_key(char *buf, size_t n);   /* 1 and its name, or 0; Escape comes back as "Escape" (cancel) */
uint32_t psp_window_keymap_bits(const uint8_t *ks, int alt, int *stick_dir, uint32_t *trig);   /* pure: for tests */

/* Controller map (SDL window only). The first PSP_PAD_ACTIONS actions (up .. select), one button each:
 * "A" "B" "X" "Y" (by position) "LB" "RB" "LT" "RT" "LS" "RS" "Back" "Start" "D-Pad Up|Down|Left|Right";
 * PlayStation names (Cross, L1, Options...) are accepted. A button another action holds swaps with it. */
#define PSP_PAD_ACTIONS 12
int psp_window_set_pad_button(const char *action, const char *button);   /* 0, -1 unknown */
void psp_window_padmap_reset(void);
int psp_window_pad_button_name(const char *action, char *buf, size_t n);
int psp_window_pad_face(int pos);   /* face position (0 bottom, 1 right, 2 left, 3 top) that does the face action pos, -1 none */
void psp_window_pad_capture(int on);           /* on: the next button goes to psp_window_pad_capture_name, not the game */
int psp_window_pad_capture_name(char *buf, size_t n);
uint32_t psp_window_padmap_bits(uint32_t pressed, uint32_t *trig);   /* pure: for tests */

/* Lock-free touch overlay input state (Android). `lx`/`ly` default to 128
 * (center); any non-128 value overrides the analog axis. */
void psp_window_set_touch_state(uint32_t buttons, uint8_t lx, uint8_t ly, uint32_t triggers);

#endif

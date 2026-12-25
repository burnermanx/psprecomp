/* Keyboard map: parse, serialise, swap on conflict, reserved keys, remapped press -> button. */
#include "psprecomp/hle.h"
#include "psprecomp/window.h"
#include <SDL.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define REQUIRE(c) do { if (!(c)) { fprintf(stderr, "keymap: line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
static char out[256];
static const char *key(const char *a) { psp_window_key_name(a, out, sizeof out); return out; }
int main(void) {
    uint8_t ks[SDL_NUM_SCANCODES]; int sd; uint32_t trig;
    /* SDL only fills its keymap after the video subsystem is initialized; the
     * dummy driver keeps this test headless. */
    SDL_setenv("SDL_VIDEODRIVER", "dummy", 1);
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "keymap: SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    psp_window_keymap_reset();
    REQUIRE(!strcmp(key("cross"), "z") && !strcmp(key("start"), "Return") && !strcmp(key("trigger_left"), "none"));
    psp_window_get_keymap(out, sizeof out); REQUIRE(!*out);
    /* reserved and unknown */
    REQUIRE(psp_window_set_key("cross", "Escape") == -2 && psp_window_set_key("cross", "F12") == -2);
    REQUIRE(psp_window_set_key("cross", "F9") == -2 && psp_window_set_key("cross", "F11") == -2);
    REQUIRE(psp_window_set_key("nope", "z") == -1 && psp_window_set_key("cross", "NoSuchKey") == -1);
    REQUIRE(psp_window_set_key("cross", "none") == -1);
    REQUIRE(!strcmp(key("cross"), "z"));
    /* swap: cross takes x, circle gets z */
    REQUIRE(psp_window_set_key("cross", "x") == 0);
    REQUIRE(!strcmp(key("cross"), "x") && !strcmp(key("circle"), "z"));
    /* a remapped press fires the right button, the old key no longer does */
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_X] = 1;
    REQUIRE(psp_window_keymap_bits(ks, 0, &sd, &trig) == 0x4000);
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_Z] = 1;
    REQUIRE(psp_window_keymap_bits(ks, 0, &sd, &trig) == 0x2000);
    /* triggers and stick */
    REQUIRE(psp_window_set_key("trigger_right", "k") == 0);
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_K] = 1; trig = 0;
    psp_window_keymap_bits(ks, 0, &sd, &trig); REQUIRE(trig != 0);
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_R] = 1;
    psp_window_keymap_bits(ks, 0, &sd, NULL); REQUIRE(sd == 1);
    /* the spin: no key unless the game gives it one; on a Shift, either Shift, but not one that another action holds */
    REQUIRE(!strcmp(key("stick_spin"), "none") && !strcmp(psp_window_action_name(16), "stick_spin") && !psp_window_action_name(17));
    REQUIRE(psp_window_set_default_key("stick_spin", "Shift") == 0 && psp_window_set_default_key("stick_spin", "Escape") == -1);
    REQUIRE(psp_window_set_key("stick_spin", "Right Shift") == 0);
    for (int sc = SDL_SCANCODE_LSHIFT, k = 0; k < 2; k++, sc = SDL_SCANCODE_RSHIFT) {
        memset(ks, 0, sizeof ks); ks[sc] = 1; trig = 0;
        REQUIRE(psp_window_keymap_bits(ks, 0, &sd, &trig) == 0 && trig == PSP_STICK_SPIN && sd == 0);
    }
    REQUIRE(psp_window_set_key("trigger_left", "Left Shift") == 0);
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_LSHIFT] = 1; trig = 0;
    psp_window_keymap_bits(ks, 0, &sd, &trig); REQUIRE(trig == PSP_TRIG_LEFT);
    memset(ks, 0, sizeof ks); trig = 0;
    psp_window_keymap_bits(ks, 0, &sd, &trig); REQUIRE(trig == 0);
    REQUIRE(psp_window_set_key("stick_spin", "none") == 0 && psp_window_set_key("trigger_left", "none") == 0);
    REQUIRE(psp_window_set_key("cross", "x") == 0);
    /* Alt+Enter is not START */
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_RETURN] = 1;
    REQUIRE(psp_window_keymap_bits(ks, 0, &sd, &trig) == 0x0008);
    REQUIRE(psp_window_keymap_bits(ks, 1, &sd, &trig) == 0);
    /* round trip */
    char spec[256]; psp_window_get_keymap(spec, sizeof spec);
    psp_window_keymap_reset();
    REQUIRE(psp_window_set_keymap(spec) == 0);
    REQUIRE(!strcmp(key("cross"), "x") && !strcmp(key("circle"), "z") && !strcmp(key("trigger_right"), "k"));
    char spec2[256]; psp_window_get_keymap(spec2, sizeof spec2); REQUIRE(!strcmp(spec, spec2));
    REQUIRE(psp_window_set_keymap("cross=Escape,bogus=1,start=Space") == 2);
    REQUIRE(!strcmp(key("start"), "Space") && !strcmp(key("cross"), "z"));   /* reset first: spec replaces */
    psp_window_keymap_reset();
    /* names a browser-based launcher writes */
    REQUIRE(psp_window_set_key("l", "Shift") == 0 && !strcmp(key("l"), "Left Shift"));
    REQUIRE(psp_window_set_key("r", "Numpad 1") == 0 && !strcmp(key("r"), "Keypad 1"));
    psp_window_keymap_reset();
    /* controller: default, swap, PlayStation names, triggers (sources: A=0 B=1 ... LT=6) */
    psp_window_padmap_reset(); trig = 0;
    REQUIRE(psp_window_padmap_bits(1u << 0, &trig) == 0x4000 && psp_window_pad_face(0) == 0);
    REQUIRE(psp_window_set_pad_button("cross", "Circle") == 0);
    REQUIRE(psp_window_padmap_bits(1u << 1, &trig) == 0x4000 && psp_window_padmap_bits(1u << 0, &trig) == 0x2000);
    REQUIRE(psp_window_pad_face(0) == 1 && psp_window_pad_face(1) == 0);
    trig = 0; REQUIRE(psp_window_padmap_bits(1u << 6, &trig) == 0 && trig != 0);
    REQUIRE(psp_window_set_pad_button("l", "LT") == 0);
    trig = 0; REQUIRE(psp_window_padmap_bits(1u << 6, &trig) == 0x0100 && trig == 0);
    REQUIRE(psp_window_set_pad_button("cross", "Z") == -1 && psp_window_set_pad_button("stick_left", "A") == -1);
    psp_window_padmap_reset();
    puts("keymap: ok");
    SDL_Quit();
    /* the fixed menu keys: the player's map does not move them */
    memset(ks, 0, sizeof ks);
    psp_window_set_keymap("cross=Return,l=Up");
    ks[SDL_SCANCODE_RETURN] = 1; REQUIRE(psp_window_menu_bits(ks, 0, 0x2000) == 0x2000);
    REQUIRE(psp_window_menu_bits(ks, 0, 0x2008) == 0x2008);             /* Enter as START too */
    REQUIRE(psp_window_menu_bits(ks, 1, 0x2000) == 0);                 /* Alt+Enter is the full screen */
    ks[SDL_SCANCODE_RETURN] = 0; ks[SDL_SCANCODE_ESCAPE] = 1; REQUIRE(psp_window_menu_bits(ks, 0, 0x2008) == 0x4000);
    ks[SDL_SCANCODE_ESCAPE] = 0; ks[SDL_SCANCODE_UP] = 1; ks[SDL_SCANCODE_LSHIFT] = 1; ks[SDL_SCANCODE_RSHIFT] = 1;
    REQUIRE(psp_window_menu_bits(ks, 0, 0x2000) == (0x0010 | 0x0100 | 0x0200));
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_TAB] = ks[SDL_SCANCODE_BACKSPACE] = ks[SDL_SCANCODE_RCTRL] = 1;
    REQUIRE(psp_window_menu_bits(ks, 0, 0x2000) == (0x1000 | 0x0001 | 0x8000));
    memset(ks, 0, sizeof ks); ks[SDL_SCANCODE_SPACE] = ks[SDL_SCANCODE_ESCAPE] = 1;
    REQUIRE(psp_window_menu_bits(ks, 0, 0x2008 | PSP_MENU_CALIBRATING) == 0x8000);   /* Space taps, Escape is no button */
    REQUIRE(psp_window_menu_bits(ks, 0, 0x2008) == 0x4000);
    psp_window_keymap_reset();
    return 0;
}

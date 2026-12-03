/* Parsers for "is variable refresh on right now" from the text each Linux desktop gives (window.c runs the tools). Each returns
 * 1 on, 0 off, -1 the text does not say. Pure functions, tested by tests/test_vrr_probe.c. */
#pragma once
#include <stdio.h>
#include <string.h>
#include <strings.h>

/* GNOME mutter GetCurrentState (gdbus text): the current mode of a monitor lists 'variable' among its refresh-rate-mode props. */
static inline int vrr_parse_mutter(const char *buf) {
    int seen = 0, cur = 0;
    for (const char *p = buf; (p = strstr(p, "'is-current': <true>")); p++) {
        const char *b = p, *e = strchr(p, '}');
        seen = 1;
        while (b > buf && *b != '{') b--;               /* the dict of this mode's properties */
        if (e) for (const char *q = b; q < e; q++) if (!strncmp(q, "'variable'", 10)) cur = 1;
    }
    return seen ? cur : -1;
}

/* The value text after `"key"` and its colon (JSON), skipping blanks and one opening quote; NULL when the key is not there. */
static inline const char *vrr_json_val(const char *p, const char *key) {
    char k[48];
    snprintf(k, sizeof k, "\"%s\"", key);
    p = strstr(p, k);
    if (!p) return NULL;
    p += strlen(k);
    while (*p == ' ' || *p == '\t' || *p == '\n') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n') p++;
    return *p == '"' ? p + 1 : p;
}

/* kscreen-doctor -j (Plasma 5.27+/6): outputs[].vrrPolicy 0 never, 1 always, 2 automatic (on while a window asks, e.g. fullscreen). */
static inline int vrr_parse_kscreen(const char *buf) {
    int res = -1;
    for (const char *p = buf; (p = vrr_json_val(p, "vrrPolicy")); ) {
        if (*p == '1' || *p == '2') return 1;
        if (*p == '0') res = 0;
    }
    return res;
}

/* swaymsg -t get_outputs -r: "adaptive_sync_status": "enabled" | "disabled" (absent on old sway). */
static inline int vrr_parse_sway(const char *buf) {
    int res = -1;
    for (const char *p = buf; (p = vrr_json_val(p, "adaptive_sync_status")); ) {
        if (!strncmp(p, "enabled", 7)) return 1;
        if (!strncmp(p, "disabled", 8)) res = 0;
    }
    return res;
}

/* hyprctl monitors -j: "vrr": true|false (some versions 1|0). */
static inline int vrr_parse_hypr(const char *buf) {
    int res = -1;
    for (const char *p = buf; (p = vrr_json_val(p, "vrr")); ) {
        if (!strncmp(p, "true", 4) || *p == '1') return 1;
        if (!strncmp(p, "false", 5) || *p == '0') res = 0;
    }
    return res;
}

/* strcasestr is a GNU extension the Windows kit (llvm-mingw) lacks: the same with strncasecmp. */
static inline const char *vrr_find_ci(const char *h, const char *n) {
    const size_t k = strlen(n);
    for (; *h; h++) if (!strncasecmp(h, n, k)) return h;
    return NULL;
}

/* cosmic-randr list: a line "Adaptive sync: <value>" per output; the exact wording is not confirmed, so false/disabled/off mean off and any other value on. */
static inline int vrr_parse_cosmic(const char *buf) {
    int res = -1;
    for (const char *p = buf; (p = vrr_find_ci(p, "adaptive sync")); p++) {
        p += 13;
        while (*p == ' ' || *p == ':' || *p == '\t') p++;
        if (!*p || *p == '\n') continue;
        if (!strncasecmp(p, "false", 5) || !strncasecmp(p, "disabled", 8) || !strncasecmp(p, "off", 3)) { if (res < 0) res = 0; }
        else res = 1;
    }
    return res;
}

/* gamescope root properties (CARDINAL, -1 when absent): on when it was asked to use VRR (ENABLED) and the display can (CAPABLE). */
static inline int vrr_gamescope(long enabled, long capable) {
    if (enabled < 0) return -1;
    return enabled > 0 && capable > 0;
}

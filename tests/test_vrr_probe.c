/* VRR parsers. Samples marked REAL were captured here (GNOME 51, gamescope 3.17); the others follow each tool's documented format. */
#include "../src/vrr_probe.h"
#include <stdio.h>
static int bad;
#define CHK(got, want) do { if ((got) != (want)) { printf("FAIL line %d: %d != %d\n", __LINE__, (got), (want)); bad++; } } while (0)
int main(void) {
    /* mutter (REAL shape): two modes, only the current one counts */
    CHK(vrr_parse_mutter("[{'is-current': <true>, 'refresh-rate-mode': <'variable'>}, {'refresh-rate-mode': <'fixed'>}]"), 1);
    CHK(vrr_parse_mutter("[{'refresh-rate-mode': <'variable'>}, {'is-current': <true>, 'refresh-rate-mode': <'fixed'>}]"), 0);
    CHK(vrr_parse_mutter("nothing"), -1);
    /* kscreen-doctor -j (documented) */
    CHK(vrr_parse_kscreen("{\"outputs\":[{\"enabled\":true,\"name\":\"DP-1\",\"vrrPolicy\":2}]}"), 1);
    CHK(vrr_parse_kscreen("{\"outputs\":[{\"vrrPolicy\": 1}]}"), 1);
    CHK(vrr_parse_kscreen("{\"outputs\":[{\"vrrPolicy\":0}]}"), 0);
    CHK(vrr_parse_kscreen("{\"outputs\":[{\"name\":\"x\"}]}"), -1);
    /* sway (documented) */
    CHK(vrr_parse_sway("[{\"name\":\"DP-1\",\"adaptive_sync_status\": \"enabled\"}]"), 1);
    CHK(vrr_parse_sway("[{\"adaptive_sync_status\": \"disabled\"}]"), 0);
    CHK(vrr_parse_sway("[{\"name\":\"old\"}]"), -1);
    /* hyprland (documented) */
    CHK(vrr_parse_hypr("[{\"name\":\"DP-1\",\"vrr\": true}]"), 1);
    CHK(vrr_parse_hypr("[{\"vrr\": false,\"x\":1}]"), 0);
    CHK(vrr_parse_hypr("[{\"vrr\": 1}]"), 1);
    CHK(vrr_parse_hypr("[]"), -1);
    /* cosmic-randr (wording NOT confirmed) */
    CHK(vrr_parse_cosmic("DP-1 (enabled)\n  Adaptive sync: false\n"), 0);
    CHK(vrr_parse_cosmic("DP-1 (enabled)\n  Adaptive sync: automatic\n"), 1);
    CHK(vrr_parse_cosmic("DP-1\n"), -1);
    /* gamescope (REAL: headless -r 90 gave 0/0, with --adaptive-sync 1/0 capable) */
    CHK(vrr_gamescope(0, 0), 0);
    CHK(vrr_gamescope(1, 0), 0);
    CHK(vrr_gamescope(1, 1), 1);
    CHK(vrr_gamescope(-1, -1), -1);
    printf(bad ? "vrr_probe: FAIL\n" : "vrr_probe: ok\n");
    return bad != 0;
}

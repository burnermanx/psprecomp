/* psprecomp — IoFileMgrForUser.
 *
 * The PSP's file API, mapped onto a host directory. Games address the UMD as
 * `disc0:/` and the Memory Stick as `ms0:/`, so those prefixes are rewritten to
 * subdirectories of a root the host chooses.
 *
 * Reads go straight into guest memory, which means a game loading assets is
 * doing the real thing -- and a texture or model that arrives byte-correct is
 * strong evidence the recompiled code around it is behaving too.
 */

#include "psprecomp/hle.h"
#include "psprecomp/log.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <time.h>

/* ISO offsets pass 2 GB, where Windows' 32-bit long truncates. */
static int io_seek(FILE *f, int64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t)off, whence);
#endif
}

static int64_t io_tell(FILE *f) {
#if defined(_WIN32)
    return _ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}

#ifdef _WIN32
#  include <io.h>
#  include <direct.h>
#  include <sys/stat.h>
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#define MAX_FILES 64
#define MAX_DIRS  16

/* Open flags, as the guest passes them. */
#define PSP_O_RDONLY 0x0001
#define PSP_O_WRONLY 0x0002
#define PSP_O_RDWR   0x0003
#define PSP_O_APPEND 0x0100
#define PSP_O_CREAT  0x0200
#define PSP_O_TRUNC  0x0400

typedef struct { FILE *f; int used; int raw; uint64_t lba; char guest[96]; const psp_io_vfile *virt; uint64_t vpos; } io_file;

typedef struct {
    int used;
#ifdef _WIN32
    intptr_t handle;
    struct _finddata_t data;
    int first;
    int done;
#else
    DIR *dir;
#endif
} io_dir;

static io_file g_file[MAX_FILES];
/* An open file's FILE and position. A read runs without the guest CPU (psp_threadman_host_work_begin: on
 * a phone a song's data took up to 80 ms to read and the sound threads starved meanwhile), so another
 * thread may reach the same file then; every use of h->f and h->lba holds this. Never held while waiting
 * for the CPU, and nothing under it touches guest memory or registers. */
static pthread_mutex_t g_io_m = PTHREAD_MUTEX_INITIALIZER;
static int64_t g_async_res[MAX_FILES];
static io_dir  g_dir[MAX_DIRS];
static char    g_root[512];
static char    g_disc_root[512];   /* where disc0: lives when it is not <root>/disc (an update edition points at its disc's edition folder) */
static uint64_t g_bytes_read;

/* Raw UMD sectors. The game's disc check Getstats a container, seeks the raw
 * device to the file's start LBA, reads one sector and checksums it, so
 * serving sectors out of the extracted file is enough. The LBAs below are the
 * KR 1.00 disc's; another edition's are in <root>/disc_lba.txt (one "guest path
 * LBA" per line, written by the launcher from the player's own disc) and replace
 * these when psp_io_set_root reads it.
 * Any other path in <root>/disc_lba.txt is appended (up to DISC_LBA_MAX): an edition whose check stats another file (the Black
 * Square's reads USRDIR/DATA00.tpk) needs its LBA in st_private. */
#define DISC_LBA_MAX 512
static struct { char guest[200]; uint64_t lba; } g_disc_lba[DISC_LBA_MAX] = {
    { "disc0:/PSP_GAME/INSDIR/DATA.TPA",    54496 },
    { "disc0:/PSP_GAME/INSDIR/STREAMI.TPA", 155184 },
    { "disc0:/PSP_GAME/INSDIR/STREAMS.TPA", 189024 },
    { "disc0:/PSP_GAME/USRDIR/STREAMV.TPA", 469104 },
};
static size_t g_disc_lba_n = 4;

static char g_overlay_guest[160], g_overlay_host[1024];

/* Virtual read-only files (psp_io_add_virtual). Key = guest path lower-cased with "/" after "disc0:"/"ms0:" dropped. */
#define MAX_VIRT 8
static struct { char key[200]; psp_io_vfile vf; } g_virt[MAX_VIRT];

static void virt_key(const char *guest, char *out, size_t cap) {
    size_t n = 0;
    for (const char *p = guest; *p && n + 1 < cap; p++) {
        if (*p == '/' && n && out[n - 1] == ':') continue;
        out[n++] = (char)(*p >= 'A' && *p <= 'Z' ? *p + 32 : *p);
    }
    out[n] = '\0';
}

void psp_io_remove_virtual(const char *guest_path);

void psp_io_add_virtual(const char *guest_path, const psp_io_vfile *vf) {
    char key[200];
    virt_key(guest_path, key, sizeof key);
    psp_io_remove_virtual(guest_path);
    for (int i = 0; i < MAX_VIRT; i++)
        if (!g_virt[i].key[0]) {
            snprintf(g_virt[i].key, sizeof g_virt[i].key, "%s", key);
            g_virt[i].vf = *vf;
            return;
        }
}

void psp_io_remove_virtual(const char *guest_path) {   /* files already open keep reading it */
    char key[200];
    virt_key(guest_path, key, sizeof key);
    for (int i = 0; i < MAX_VIRT; i++)
        if (g_virt[i].key[0] && !strcmp(g_virt[i].key, key)) g_virt[i].key[0] = '\0';
}

static const psp_io_vfile *virt_find(const char *guest) {
    char key[200];
    virt_key(guest, key, sizeof key);
    for (int i = 0; i < MAX_VIRT; i++)
        if (g_virt[i].key[0] && !strcmp(g_virt[i].key, key)) return &g_virt[i].vf;
    return NULL;
}

/* PSPRECOMP_TRACE_IO=1, read once. */
static int trace_io(void) {
    static int on = -1;
    if (on < 0) on = getenv("PSPRECOMP_TRACE_IO") != NULL;
    return on;
}

void psp_io_set_overlay(const char *guest_path, const char *host_path) {
    g_overlay_guest[0] = g_overlay_host[0] = '\0';
    if (!guest_path || !host_path) return;
    snprintf(g_overlay_guest, sizeof g_overlay_guest, "%s", guest_path);
    snprintf(g_overlay_host, sizeof g_overlay_host, "%s", host_path);
}

/* <root>/disc_lba.txt: "disc0:/PSP_GAME/INSDIR/DATA.TPA 54496" per line; '#' starts a comment; a line that does not parse is
 * ignored; a path not in the table is appended. No file: the built-in (KR 1.00) values stay. */
static void load_disc_lba(const char *root) {
    char path[600];
    snprintf(path, sizeof path, "%s/disc_lba.txt", root);
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[400];
    while (fgets(line, sizeof line, f)) {
        char *hash = strchr(line, '#');
        if (hash) *hash = '\0';
        char guest[300];
        unsigned long long lba;
        if (sscanf(line, "%299s %llu", guest, &lba) != 2) continue;
        size_t i;
        for (i = 0; i < g_disc_lba_n; i++)
            if (!strcmp(guest, g_disc_lba[i].guest)) { g_disc_lba[i].lba = lba; break; }
        if (i == g_disc_lba_n && i < DISC_LBA_MAX && strlen(guest) < sizeof g_disc_lba[0].guest) {
            memcpy(g_disc_lba[i].guest, guest, strlen(guest) + 1);
            g_disc_lba[i].lba = lba;
            g_disc_lba_n++;
        }
    }
    fclose(f);
}

uint64_t psp_io_disc_lba(const char *guest) {
    for (size_t i = 0; i < g_disc_lba_n; i++)
        if (!strcmp(guest, g_disc_lba[i].guest)) return g_disc_lba[i].lba;
    return 0;
}

void psp_io_set_root(const char *root) {
    snprintf(g_root, sizeof g_root, "%s", root ? root : ".");
    g_disc_root[0] = '\0';
    load_disc_lba(g_root);
}

/* disc0: (and umd0:) read <disc_root>/disc instead of <root>/disc, and <disc_root>/disc_lba.txt replaces the root's LBAs: the disc
 * is the player's own, kept once, and an update's folder holds only its own files. NULL or "" goes back to <root>. */
void psp_io_set_disc_root(const char *disc_root) {
    snprintf(g_disc_root, sizeof g_disc_root, "%s", disc_root ? disc_root : "");
    if (g_disc_root[0]) load_disc_lba(g_disc_root);
}

static void escape_name(const char *in, char *out, size_t cap);

const char *psp_io_root(void) { return g_root; }
void psp_io_escape_name(const char *in, char *out, size_t cap) { escape_name(in, out, cap); }

void psp_io_reset(void) {
    memset(g_virt, 0, sizeof g_virt);
    g_overlay_guest[0] = g_overlay_host[0] = '\0';
    for (int i = 0; i < MAX_FILES; i++) {
        if (g_file[i].used && g_file[i].f) fclose(g_file[i].f);
        g_file[i].used = 0;
        g_file[i].f = NULL;
        g_file[i].raw = 0;
        g_file[i].virt = NULL;
    }
    for (int i = 0; i < MAX_DIRS; i++) {
        if (!g_dir[i].used) continue;
#ifdef _WIN32
        if (g_dir[i].handle != -1) _findclose(g_dir[i].handle);
#else
        if (g_dir[i].dir) closedir(g_dir[i].dir);
#endif
    }
    memset(g_dir, 0, sizeof g_dir);
    g_bytes_read = 0;
    if (!g_root[0]) psp_io_set_root(".");
}

void psp_io_init(void) { g_root[0] = '\0'; psp_io_reset(); }

uint64_t psp_io_bytes_read(void) { return g_bytes_read; }

/* Windows cannot create `<`, `>`, `:`, `"`, `|`, `?` or `*` in a file name.
 * The game's save folder is ULKS46236<>, so escape those bytes as %XX on the
 * host and decode them again in Dread. */
static void escape_name(const char *in, char *out, size_t cap) {
#ifdef _WIN32
    static const char hex[] = "0123456789ABCDEF";
    size_t o = 0;
    for (const char *p = in; *p && o + 4 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '<' || c == '>' || c == ':' || c == '"' ||
            c == '|' || c == '?' || c == '*') {
            out[o++] = '%';
            out[o++] = hex[c >> 4];
            out[o++] = hex[c & 15];
        } else {
            out[o++] = (char)c;
        }
    }
    out[o] = 0;
#else
    snprintf(out, cap, "%s", in);
#endif
}

static void unescape_name(const char *in, char *out, size_t cap) {
#ifdef _WIN32
    size_t o = 0;
    for (const char *p = in; *p && o + 1 < cap; p++) {
        if (p[0] == '%' && p[1] && p[2]) {
            int hi = p[1] >= '0' && p[1] <= '9' ? p[1] - '0' :
                     p[1] >= 'A' && p[1] <= 'F' ? p[1] - 'A' + 10 :
                     p[1] >= 'a' && p[1] <= 'f' ? p[1] - 'a' + 10 : -1;
            int lo = p[2] >= '0' && p[2] <= '9' ? p[2] - '0' :
                     p[2] >= 'A' && p[2] <= 'F' ? p[2] - 'A' + 10 :
                     p[2] >= 'a' && p[2] <= 'f' ? p[2] - 'a' + 10 : -1;
            if (hi >= 0 && lo >= 0) {
                out[o++] = (char)(hi * 16 + lo);
                p += 2;
                continue;
            }
        }
        out[o++] = *p;
    }
    out[o] = 0;
#else
    snprintf(out, cap, "%s", in);
#endif
}

static int ascii_tolower(int c) {
    return (c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c;
}

static int ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int ca = ascii_tolower((unsigned char)a[i]);
        int cb = ascii_tolower((unsigned char)b[i]);
        if (ca != cb || ca == 0) return ca - cb;
    }
    return 0;
}

#ifndef _WIN32
static int ascii_strcasecmp(const char *a, const char *b) {
    while (*a && *b) {
        int ca = ascii_tolower((unsigned char)*a++);
        int cb = ascii_tolower((unsigned char)*b++);
        if (ca != cb) return ca - cb;
    }
    return ascii_tolower((unsigned char)*a) - ascii_tolower((unsigned char)*b);
}

static void path_join(char *dst, size_t cap, const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la + 1 + lb + 1 > cap) {
        if (cap) dst[0] = '\0';
        return;
    }
    memcpy(dst, a, la);
    dst[la] = '/';
    memcpy(dst + la + 1, b, lb + 1);
}

/* The PSP Memory Stick is FAT32 (case-insensitive). On case-sensitive host
 * filesystems (Linux/Android), fall back to component-wise case-insensitive
 * lookup under <root>/ms when the exact path does not exist. */
static void resolve_ms_case_insensitive(const char *base, const char *rel, char *out, size_t cap) {
    path_join(out, cap, base, rel);
    struct stat st;
    if (!rel[0] || !out[0] || stat(out, &st) == 0) return;

    char cur[1024];
    size_t blen = strlen(base);
    if (blen >= sizeof cur) return;
    memcpy(cur, base, blen + 1);

    const char *p = rel;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *slash = strchr(p, '/');
        size_t len = slash ? (size_t)(slash - p) : strlen(p);
        char seg[256];
        if (len >= sizeof seg) len = sizeof seg - 1;
        memcpy(seg, p, len);
        seg[len] = '\0';

        char cand[1024];
        path_join(cand, sizeof cand, cur, seg);
        if (cand[0] && stat(cand, &st) == 0) {
            memcpy(cur, cand, strlen(cand) + 1);
        } else {
            DIR *d = opendir(cur);
            int found = 0;
            if (d) {
                struct dirent *de;
                while ((de = readdir(d)) != NULL) {
                    if (ascii_strcasecmp(de->d_name, seg) == 0) {
                        path_join(cand, sizeof cand, cur, de->d_name);
                        if (cand[0]) {
                            memcpy(cur, cand, strlen(cand) + 1);
                            found = 1;
                        }
                        break;
                    }
                }
                closedir(d);
            }
            if (!found) {
                /* Component does not exist yet (e.g. O_CREAT / Mkdir): append remaining verbatim. */
                path_join(out, cap, cur, p);
                return;
            }
        }
        p = slash ? (slash + 1) : (p + len);
    }
    size_t clen = strlen(cur);
    if (clen < cap) memcpy(out, cur, clen + 1);
}
#endif

/* Rewrite a PSP path into a host path. The device prefix becomes a
 * subdirectory so a disc image and a memory-stick image can coexist under one
 * root without colliding. Handles both `ms0:/...` and `ms0:...` (no leading
 * slash) and resolves `ms0:` case-insensitively on POSIX hosts. */
static void map_path(const char *guest, char *out, size_t cap) {
    const char *p = guest;
    const char *sub = "disc";

    if      (!ascii_strncasecmp(p, "disc0:", 6)) { p += 6; sub = "disc"; }
    else if (!ascii_strncasecmp(p, "umd0:",  5)) { p += 5; sub = "disc"; }
    else if (!ascii_strncasecmp(p, "ms0:",   4)) { p += 4; sub = "ms";   }
    else if (!ascii_strncasecmp(p, "flash0:",7)) { p += 7; sub = "flash";}
    else if (!ascii_strncasecmp(p, "host0:", 6)) { p += 6; sub = "host"; }

    while (*p == '/' || *p == '\\') p++;
    char norm[1024];
    size_t ni = 0;
    for (; *p && ni + 1 < sizeof norm; p++)
        norm[ni++] = (*p == '\\') ? '/' : *p;
    norm[ni] = '\0';

    char esc[1024];
    escape_name(norm, esc, sizeof esc);
    const char *root = (g_disc_root[0] && !strcmp(sub, "disc")) ? g_disc_root : g_root;
#ifndef _WIN32
    if (!strcmp(sub, "ms")) {
        char base[1024];
        snprintf(base, sizeof base, "%s/ms", root);
        resolve_ms_case_insensitive(base, esc, out, cap);
        return;
    }
#endif
    snprintf(out, cap, "%s/%s/%s", root, sub, esc);
}

int psp_io_host_path(const char *guest, char *out, size_t cap) {
    struct stat st;
    map_path(guest, out, cap);
    return stat(out, &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG;
}

static void hle_Open(void) {
    char guest[512], host[1024];
    uint32_t name = psp_arg(0);
    if (!name) {
        if (getenv("PSPRECOMP_TRACE_IO"))
            fprintf(stderr, "io: open (null): invalid argument\n");
        psp_ret(0x80010016u);  /* EINVAL; address zero may still be mapped */
        return;
    }
    psp_str(name, guest, sizeof guest);
    uint32_t flags = psp_arg(1);

    /* The raw UMD device: no host file, just a sector cursor. */
    if (!strncmp(guest, "umd0:", 5) && (guest[5] == '\0' || guest[5] == '/')) {
        for (int i = 0; i < MAX_FILES; i++) {
            if (g_file[i].used) continue;
            g_file[i].used = 1;
            g_file[i].raw = 1;
            g_file[i].lba = 0;
            psp_ret((uint32_t)(i + 3));
            return;
        }
        psp_ret(0x80010018);
        return;
    }
    /* An empty filename maps to root/disc/. POSIX fopen may open that directory
     * successfully, handing the guest a file descriptor that cannot read data. */
    if (!guest[0]) {
        if (getenv("PSPRECOMP_TRACE_IO"))
            fprintf(stderr, "io: open (empty): not found\n");
        psp_ret(0x80010002u);  /* ENOENT */
        return;
    }
    map_path(guest, host, sizeof host);
    if (g_overlay_guest[0] && !(flags & (PSP_O_WRONLY | PSP_O_TRUNC | PSP_O_APPEND | PSP_O_CREAT))) {
        char ov[1024];
        map_path(g_overlay_guest, ov, sizeof ov);
        if (!strcmp(ov, host)) snprintf(host, sizeof host, "%s", g_overlay_host);
    }

    if (!(flags & (PSP_O_WRONLY | PSP_O_TRUNC | PSP_O_APPEND | PSP_O_CREAT))) {
        const psp_io_vfile *vf = virt_find(guest);
        if (vf) {
            for (int i = 0; i < MAX_FILES; i++) {
                if (g_file[i].used) continue;
                g_file[i].f = NULL;
                g_file[i].virt = vf;
                g_file[i].vpos = 0;
                g_file[i].used = 1;
                snprintf(g_file[i].guest, sizeof g_file[i].guest, "%s", guest);
                if (getenv("PSPRECOMP_TRACE_IO")) psp_log("io: open \"%s\" -> virtual (%llu bytes) fd %d: ok\n", guest, (unsigned long long)vf->size, i + 3);
                psp_ret((uint32_t)(i + 3));
                return;
            }
            psp_ret(0x80010018);
            return;
        }
    }

    const char *mode = "rb";
    if (flags & PSP_O_TRUNC)                  mode = (flags & PSP_O_RDWR) == PSP_O_RDWR ? "w+b" : "wb";
    else if (flags & PSP_O_APPEND)            mode = "ab";
    else if ((flags & PSP_O_RDWR) == PSP_O_RDWR) mode = "r+b";
    else if (flags & PSP_O_WRONLY)            mode = "r+b";   /* CREAT without TRUNC keeps what is there; a new file is made below */

    FILE *f = fopen(host, mode);
    if (!f && (flags & PSP_O_CREAT)) f = fopen(host, "w+b");
    /* PSPRECOMP_TRACE_IO=1 names every open and whether it worked. A game
     * that cannot find its assets usually does not crash; it waits. */
    if (getenv("PSPRECOMP_TRACE_IO"))
        psp_log("io: open \"%s\" -> \"%s\" flags 0x%X: %s\n",
                guest, host, flags, f ? "ok" : "not found");
    if (!f) {
        /* A failed open is normal (a game probing for a save file) and is not
         * worth a warning, but the mapped path is worth knowing when a game
         * cannot find assets it expects. */
        psp_ret(0x80010002);          /* ENOENT */
        return;
    }

    for (int i = 0; i < MAX_FILES; i++) {
        if (g_file[i].used) continue;
        g_file[i].f = f;
        g_file[i].virt = NULL;
        g_file[i].used = 1;
        snprintf(g_file[i].guest, sizeof g_file[i].guest, "%s", guest);
        psp_ret((uint32_t)(i + 3));   /* 0-2 are reserved for the std streams */
        return;
    }
    fclose(f);
    psp_ret(0x80010018);              /* too many open files */
}

/* SceIoStat is 88 guest bytes, independent of the host's struct stat layout.
 * Layout and type bits: PSPSDK src/user/pspiofilemgr_stat.h (BSD).
 * The file-backed mount has no disc-sector metadata: st_private stays zero.
 * Times use UTC and whole seconds; ctime is the host birth time on macOS and
 * the host ctime elsewhere (not a promise of portable creation-time support). */
static void stat_date(uint32_t at, time_t value) {
    struct tm date;
#ifdef _WIN32
    if (gmtime_s(&date, &value) != 0) return;
#else
    if (!gmtime_r(&value, &date)) return;
#endif
    psp_write16(at,      (uint16_t)(date.tm_year + 1900));
    psp_write16(at + 2,  (uint16_t)(date.tm_mon + 1));
    psp_write16(at + 4,  (uint16_t)date.tm_mday);
    psp_write16(at + 6,  (uint16_t)date.tm_hour);
    psp_write16(at + 8,  (uint16_t)date.tm_min);
    psp_write16(at + 10, (uint16_t)date.tm_sec);
}

static void hle_Getstat(void) {
    uint32_t name = psp_arg(0), out = psp_arg(1);
    char guest[512], host[1024];
    if (!name || !out || !psp_mem_ptr(out, 88)) {
        psp_ret(0x80010016u);  /* EINVAL; reject before any output write */
        return;
    }
    unsigned n;
    for (n = 0; n < sizeof guest; n++) {
        const char *p = (const char *)psp_mem_ptr(name + n, 1);
        if (!p) { psp_ret(0x80010016u); return; }
        guest[n] = *p;
        if (!guest[n]) break;
    }
    if (!n || n == sizeof guest) { psp_ret(0x80010016u); return; }
    map_path(guest, host, sizeof host);
    if (g_overlay_guest[0]) {          /* the size the game sees is the overlay's; the LBA stays the disc's */
        char ov[1024];
        map_path(g_overlay_guest, ov, sizeof ov);
        if (!strcmp(ov, host)) snprintf(host, sizeof host, "%s", g_overlay_host);
    }
#ifdef _WIN32
    struct _stat64 st;
    int rc = _stat64(host, &st);
#else
    struct stat st;
    int rc = stat(host, &st);
#endif
    if (rc != 0) {
        uint32_t error = 0x80010005u;  /* EIO for other host failures */
        if (errno == ENOENT || errno == ENOTDIR) error = 0x80010002u;
        else if (errno == EACCES) error = 0x8001000Du;
        psp_ret(error);
        return;
    }
#ifdef _WIN32
    int directory = (st.st_mode & _S_IFMT) == _S_IFDIR;
    int regular = (st.st_mode & _S_IFMT) == _S_IFREG;
#else
    int directory = S_ISDIR(st.st_mode);
    int regular = S_ISREG(st.st_mode);
#endif
    if (!directory && !regular) { psp_ret(0x80010016u); return; }
    for (unsigned i = 0; i < 88; i++) psp_write8(out + i, 0);
    psp_write32(out, (directory ? 0x1000u : 0x2000u) | (st.st_mode & 0777u));
    psp_write32(out + 4, directory ? 0x10u : 0x20u);
    uint64_t size = (uint64_t)st.st_size;
    if (regular) { const psp_io_vfile *vf = virt_find(guest); if (vf) size = vf->size; }
    psp_write32(out + 8, (uint32_t)size);
    psp_write32(out + 12, (uint32_t)(size >> 32));
#ifdef __APPLE__
    stat_date(out + 16, st.st_birthtime);
#else
    stat_date(out + 16, st.st_ctime);
#endif
    stat_date(out + 32, st.st_atime);
    stat_date(out + 48, st.st_mtime);
    /* st_private[0..1] is the file's start LBA, which the disc check reads (zero when the root has no LBA table). */
    for (size_t i = 0; i < g_disc_lba_n; i++)
        if (!strcmp(guest, g_disc_lba[i].guest)) {
            psp_write32(out + 64, (uint32_t)g_disc_lba[i].lba);
            psp_write32(out + 68, (uint32_t)(g_disc_lba[i].lba >> 32));
        }
    psp_ret(0);
}

static io_file *fd_arg(void) {
    int32_t fd = (int32_t)psp_arg(0) - 3;
    if (fd < 0 || fd >= MAX_FILES || !g_file[fd].used) return NULL;
    return &g_file[fd];
}

static void hle_Close(void) {
    io_file *h = fd_arg();
    if (!h) { psp_ret(0x80020323); return; }
    pthread_mutex_lock(&g_io_m);
    if (h->f) fclose(h->f);
    h->f = NULL;
    h->raw = 0;
    h->used = 0;
    pthread_mutex_unlock(&g_io_m);
    psp_ret(0);
}

/* Fill dst from the container whose LBA range covers the cursor. Returns the
 * bytes read and advances the cursor by whole sectors. */
static int raw_read(io_file *h, uint8_t *dst, uint32_t bytes) {
    const char *guest = NULL;
    uint64_t base = 0;
    for (size_t i = 0; i < g_disc_lba_n; i++) {
        if (h->lba >= g_disc_lba[i].lba && g_disc_lba[i].lba >= base) {
            base = g_disc_lba[i].lba;
            guest = g_disc_lba[i].guest;
        }
    }
    if (!guest) return 0;
    char host[1024];
    map_path(guest, host, sizeof host);
    /* With an overlay on this container the data sectors come from it (the
     * game addresses entries by the offsets of the table it read), but the
     * container's first sector -- all the disc check looks at -- stays the
     * disc's own. */
    if (g_overlay_guest[0] && !strcmp(guest, g_overlay_guest) && h->lba != base)
        snprintf(host, sizeof host, "%s", g_overlay_host);
    FILE *f = fopen(host, "rb");
    if (!f) return 0;
    io_seek(f, (int64_t)(h->lba - base) * 2048, SEEK_SET);
    size_t got = fread(dst, 1, bytes, f);
    fclose(f);
    if (trace_io())
        psp_log("io: raw read lba %llu (+%llu in %s) %u bytes -> %zu\n", (unsigned long long)h->lba,
                (unsigned long long)(h->lba - base), guest, bytes, got);
    h->lba += (got + 2047) / 2048;
    return (int)got;
}

static void hle_Read(void) {
    io_file *h = fd_arg();
    uint32_t dst = psp_arg(1), size = psp_arg(2);
    if (!h) { psp_ret(0x80020323); return; }
    if (!dst) { psp_ret(0x80020130); return; }
    if (!size) { psp_ret(0); return; }

    if (h->raw) {
        uint8_t *tmp = (uint8_t *)malloc(size);
        if (!tmp) { psp_ret(0x80020190); return; }
        pthread_mutex_lock(&g_io_m);
        const int tok = psp_threadman_host_work_begin();
        int got = raw_read(h, tmp, size);
        pthread_mutex_unlock(&g_io_m);
        psp_threadman_host_work_end(tok);
        for (int i = 0; i < got; i++) psp_write8(dst + (uint32_t)i, tmp[i]);
        free(tmp);
        g_bytes_read += (uint64_t)got;
        psp_ret((uint32_t)got);
        return;
    }

    /* Read through a host buffer and then place it, so a read that straddles
     * the end of a guest region is rejected by the memory layer rather than
     * writing past it. */
    uint8_t *tmp = (uint8_t *)malloc(size);
    if (!tmp) { psp_ret(0x80020190); return; }

    pthread_mutex_lock(&g_io_m);
    const int tok = psp_threadman_host_work_begin();   /* the read is host work: the others run */
    long pos_before = trace_io() ? (long)(h->virt ? h->vpos : (uint64_t)io_tell(h->f)) : 0;
    size_t got;
    if (h->virt) {
        int64_t r = h->virt->size > h->vpos ? h->virt->read(h->virt->ctx, h->vpos, tmp, (size_t)(h->virt->size - h->vpos < size ? h->virt->size - h->vpos : size)) : 0;
        got = r > 0 ? (size_t)r : 0;
        h->vpos += got;
    } else {
        got = fread(tmp, 1, size, h->f);
    }
    pthread_mutex_unlock(&g_io_m);
    psp_threadman_host_work_end(tok);
    if (trace_io())
        psp_log("io: read fd %d at %ld size %u -> %zu\n", (int)psp_arg(0), pos_before, size, got);
    if (got && psp_mem_write_block(dst, tmp, (uint32_t)got) != 0) {
        /* Fall back to byte-at-a-time so a partially mapped destination still
         * gets what fits, and the bad-access counter records the rest. */
        for (size_t i = 0; i < got; i++) psp_write8(dst + (uint32_t)i, tmp[i]);
    }
    free(tmp);
    g_bytes_read += got;
    psp_ret((uint32_t)got);
}

static void hle_Write(void) {
    io_file *h = fd_arg();
    uint32_t src = psp_arg(1), size = psp_arg(2);

    /* fd 1 and 2 are stdout/stderr: a game writing there is talking to us. */
    int32_t fd = (int32_t)psp_arg(0);
    if (fd == 1 || fd == 2) {
        for (uint32_t i = 0; i < size; i++) psp_log_putc(psp_read8(src + i));
        psp_ret(size);
        return;
    }
    if (!h) { psp_ret(0x80020323); return; }
    if (!h->f) { psp_ret(0x80010009u); return; }   /* raw device or virtual (read-only) file */

    uint8_t *tmp = (uint8_t *)malloc(size ? size : 1);
    if (!tmp) { psp_ret(0x80020190); return; }
    for (uint32_t i = 0; i < size; i++) tmp[i] = psp_read8(src + i);
    /* EMOTIONALSENSE_TRACE_SAVE=1: every guest write to a file, with the
     * vblank, the file offset and the caller. How the game saves is not
     * documented anywhere; this is how it is found out. */
    static int trace_save = -1;
    if (trace_save < 0) {
        const char *e = getenv("EMOTIONALSENSE_TRACE_SAVE");
        trace_save = e && e[0] && e[0] != '0';
    }
    pthread_mutex_lock(&g_io_m);
    if (trace_save)
        psp_log("save: write vblank=%llu \"%s\" off=%ld size=%u ra=0x%08X\n",
                (unsigned long long)psp_display_vblanks(), h->guest,
                ftell(h->f), size, psp_cpu.r[PSP_REG_RA]);
    size_t put = fwrite(tmp, 1, size, h->f);
    pthread_mutex_unlock(&g_io_m);
    free(tmp);
    psp_ret((uint32_t)put);
}

/* sceIoLseek takes a 64-bit offset and returns one. Under o32 a 64-bit
 * argument is register-aligned, so it lands in $a2:$a3 rather than $a1:$a2 --
 * and the result comes back in $v0:$v1. Getting either wrong makes every seek
 * land somewhere plausible but wrong. */
static void hle_Lseek(void) {
    io_file *h = fd_arg();
    uint64_t off = (uint64_t)psp_arg(2) | ((uint64_t)psp_arg(3) << 32);
    uint32_t whence = psp_arg(4);
    if (!h) { psp_ret(0x80020323); return; }

    pthread_mutex_lock(&g_io_m);
    if (h->raw) {
        /* Raw device positions are in 2048-byte sectors. */
        if (whence == 0) h->lba = off;
        else if (whence == 1) h->lba += off;
        const uint64_t lba = h->lba;
        pthread_mutex_unlock(&g_io_m);
        psp_cpu.r[PSP_REG_V0] = (uint32_t)lba;
        psp_cpu.r[PSP_REG_V1] = (uint32_t)(lba >> 32);
        return;
    }

    if (h->virt) {
        int64_t base = whence == 1 ? (int64_t)h->vpos : whence == 2 ? (int64_t)h->virt->size : 0;
        if (base + (int64_t)off < 0) { pthread_mutex_unlock(&g_io_m); psp_ret(0xFFFFFFFFu); return; }
        h->vpos = (uint64_t)(base + (int64_t)off);
        const uint64_t pos = h->vpos;
        pthread_mutex_unlock(&g_io_m);
        psp_cpu.r[PSP_REG_V0] = (uint32_t)pos;
        psp_cpu.r[PSP_REG_V1] = (uint32_t)(pos >> 32);
        return;
    }

    int w = (whence == 1) ? SEEK_CUR : (whence == 2) ? SEEK_END : SEEK_SET;
    if (io_seek(h->f, (int64_t)off, w) != 0) { pthread_mutex_unlock(&g_io_m); psp_ret(0xFFFFFFFFu); return; }

    int64_t pos = io_tell(h->f);
    pthread_mutex_unlock(&g_io_m);
    psp_cpu.r[PSP_REG_V0] = (uint32_t)pos;
    psp_cpu.r[PSP_REG_V1] = (uint32_t)(pos >> 32);
}

static void hle_Rename(void) {
    char a[512], b[512], ha[1024], hb[1024];
    psp_str(psp_arg(0), a, sizeof a);
    psp_str(psp_arg(1), b, sizeof b);
    map_path(a, ha, sizeof ha);
    map_path(b, hb, sizeof hb);
    psp_ret(rename(ha, hb) == 0 ? 0 : 0x80010002);
}

/* ---- directories --------------------------------------------------------- */

static void hle_Dopen(void) {
    char guest[512], host[1024];
    psp_str(psp_arg(0), guest, sizeof guest);
    map_path(guest, host, sizeof host);
    if (getenv("PSPRECOMP_TRACE_IO")) psp_log("io: Dopen %s\n", guest);

    for (int i = 0; i < MAX_DIRS; i++) {
        if (g_dir[i].used) continue;
#ifdef _WIN32
        char pattern[1088];
        snprintf(pattern, sizeof pattern, "%s/*", host);
        g_dir[i].handle = _findfirst(pattern, &g_dir[i].data);
        if (g_dir[i].handle == -1) { psp_ret(0x80010002); return; }
        g_dir[i].first = 1;
        g_dir[i].done = 0;
#else
        g_dir[i].dir = opendir(host);
        if (!g_dir[i].dir) { psp_ret(0x80010002); return; }
#endif
        g_dir[i].used = 1;
        psp_ret((uint32_t)(i + 1));
        return;
    }
    psp_ret(0x80010018);
}

/* Fill a SceIoDirent. Only the name is populated: games use Dread to enumerate
 * save slots and asset directories by name, and a wrong stat block would be
 * worse than an empty one. */
static void hle_Dread(void) {
    int32_t id = (int32_t)psp_arg(0) - 1;
    uint32_t dirent = psp_arg(1);
    if (id < 0 || id >= MAX_DIRS || !g_dir[id].used) { psp_ret(0x80020323); return; }

    const char *name = NULL;
#ifdef _WIN32
    if (g_dir[id].done) { psp_ret(0); return; }
    if (g_dir[id].first) {
        g_dir[id].first = 0;
        name = g_dir[id].data.name;
    } else if (_findnext(g_dir[id].handle, &g_dir[id].data) == 0) {
        name = g_dir[id].data.name;
    } else {
        g_dir[id].done = 1;
        psp_ret(0);
        return;
    }
#else
    struct dirent *de = readdir(g_dir[id].dir);
    if (!de) { psp_ret(0); return; }
    name = de->d_name;
#endif

    /* SceIoDirent: a 52-byte SceIoStat, then char d_name[256]. */
    char guest_name[256];
    unescape_name(name, guest_name, sizeof guest_name);
    for (int i = 0; i < 52; i++) psp_write8(dirent + (uint32_t)i, 0);
    uint32_t at = dirent + 52;
    for (uint32_t i = 0; i < 255 && guest_name[i]; i++) psp_write8(at + i, (uint8_t)guest_name[i]);
    psp_write8(at + (uint32_t)strlen(guest_name), 0);

    psp_ret(1);                       /* more entries may follow */
}

static void hle_Dclose(void) {
    int32_t id = (int32_t)psp_arg(0) - 1;
    if (id < 0 || id >= MAX_DIRS || !g_dir[id].used) { psp_ret(0x80020323); return; }
#ifdef _WIN32
    if (g_dir[id].handle != -1) _findclose(g_dir[id].handle);
#else
    if (g_dir[id].dir) closedir(g_dir[id].dir);
#endif
    g_dir[id].used = 0;
    psp_ret(0);
}

/* ---- async I/O and filesystem helpers ------------------------------------ */

static void hle_OpenAsync(void) {
    hle_Open();
    int32_t fd = (int32_t)psp_cpu.r[PSP_REG_V0];
    if (fd >= 3 && fd - 3 < MAX_FILES) {
        g_async_res[fd - 3] = fd;
        /* Return the file descriptor as an async handle */
        psp_ret((uint32_t)fd);
    }
}

static void hle_CloseAsync(void) {
    int32_t idx = (int32_t)psp_arg(0) - 3;
    hle_Close();
    if (idx >= 0 && idx < MAX_FILES && psp_cpu.r[PSP_REG_V0] == 0) {
        g_async_res[idx] = 0;
        psp_ret(0);
    }
}

static void hle_ReadAsync(void) {
    int32_t idx = (int32_t)psp_arg(0) - 3;
    hle_Read();
    int32_t got = (int32_t)psp_cpu.r[PSP_REG_V0];
    if (idx >= 0 && idx < MAX_FILES && got >= 0) {
        g_async_res[idx] = got;
        psp_ret(0);
    }
}

static void hle_WriteAsync(void) {
    int32_t idx = (int32_t)psp_arg(0) - 3;
    hle_Write();
    int32_t put = (int32_t)psp_cpu.r[PSP_REG_V0];
    if (idx >= 0 && idx < MAX_FILES && put >= 0) {
        g_async_res[idx] = put;
        psp_ret(0);
    }
}

static void hle_LseekAsync(void) {
    int32_t idx = (int32_t)psp_arg(0) - 3;
    hle_Lseek();
    uint32_t lo = psp_cpu.r[PSP_REG_V0], hi = psp_cpu.r[PSP_REG_V1];
    if (idx >= 0 && idx < MAX_FILES && lo != 0xFFFFFFFFu) {
        g_async_res[idx] = (int64_t)((uint64_t)lo | ((uint64_t)hi << 32));
        psp_ret(0);
    }
}

static void hle_WaitAsync(void) {
    int32_t idx = (int32_t)psp_arg(0) - 3;
    uint32_t res_ptr = psp_arg(1);
    if (idx < 0 || idx >= MAX_FILES) { psp_ret(0x80020323); return; }
    uint64_t r = (uint64_t)g_async_res[idx];
    if (res_ptr) {
        psp_write32(res_ptr + 0, (uint32_t)r);
        psp_write32(res_ptr + 4, (uint32_t)(r >> 32));
    }
    psp_ret(0);   /* 0 = operation completed */
}

static void hle_Chstat(void) { psp_ret(0); }

static void hle_Mkdir(void) {
    char guest[512], host[1024];
    psp_str(psp_arg(0), guest, sizeof guest);
    map_path(guest, host, sizeof host);
#ifdef _WIN32
    _mkdir(host);
#else
    mkdir(host, 0755);
#endif
    psp_ret(0);
}

static void hle_Remove(void) {
    char guest[512], host[1024];
    psp_str(psp_arg(0), guest, sizeof guest);
    map_path(guest, host, sizeof host);
    psp_ret(remove(host) == 0 ? 0 : 0x80010002);
}

static void hle_Rmdir(void) {
    char guest[512], host[1024];
    psp_str(psp_arg(0), guest, sizeof guest);
    map_path(guest, host, sizeof host);
#ifdef _WIN32
    psp_ret(_rmdir(host) == 0 ? 0 : 0x80010002);
#else
    psp_ret(rmdir(host) == 0 ? 0 : 0x80010002);
#endif
}

static void hle_Devctl(void) {
    /* (dev, cmd, indata, inlen, outdata, outlen) */
    uint32_t cmd = psp_arg(1);
    uint32_t indata = psp_arg(2);
    uint32_t outdata = psp_arg(4);
    /* 0x02425818: get free space on ms0: (writes SceDevInf via pointer at indata). */
    if (cmd == 0x02425818u && indata) {
        uint32_t buf = psp_read32(indata);
        if (buf) {
            psp_write32(buf + 0,  65536);  /* max clusters */
            psp_write32(buf + 4,  32768);  /* free clusters (~1 GiB) */
            psp_write32(buf + 8,  32768);  /* max sectors */
            psp_write32(buf + 12, 512);    /* sector size */
            psp_write32(buf + 16, 64);     /* sectors per cluster */
        }
    } else if (cmd == 0x02415821u && indata) {
        /* register for "Memory Stick inserted": a PSP with a card calls the callback right away */
        psp_callback_notify(psp_read32(indata), 1);
    } else if (outdata) {
        psp_write32(outdata, 1);
    }
    psp_ret(0);
}

/* The anti-copy check at 0x14868 times two raw UMD reads. It requires >=20 ms
 * for read 1, >=30 ms for read 2, and >=50 ms from the end of CRC 1 through
 * seek 2 + read 2. Seek 25 + read 35 gives 35/35/60. */
#define UMD_SEEK_US 25000
#define UMD_READ_US 35000

static void hle_Ioctl(void) {
    io_file *h = fd_arg();
    uint32_t cmd = psp_arg(1);
    uint32_t indata = psp_arg(2);
    uint32_t outdata = psp_arg(4), outlen = psp_arg(5);

    if (h && h->raw) {
        int trace = getenv("PSPRECOMP_TRACE_IO") != NULL;
        uint64_t t0 = trace ? psp_clock_us() : 0;
        if (cmd == 0x01F100A6u && indata) {
            /* Seek to a 64-bit LBA (input is {u64 lba, u64 pad}). */
            const uint64_t lba = (uint64_t)psp_read32(indata) | ((uint64_t)psp_read32(indata + 4) << 32);
            pthread_mutex_lock(&g_io_m);
            h->lba = lba;
            pthread_mutex_unlock(&g_io_m);
            psp_threadman_sleep_exact(UMD_SEEK_US);
            if (trace)
                psp_log("io: ioctl raw seek lba=%llu dt=%llums\n",
                        (unsigned long long)h->lba,
                        (unsigned long long)(psp_clock_us() - t0) / 1000);
            psp_ret(0);
            return;
        }
        if (cmd == 0x01F30003u) {
            /* Uncached read of N sectors; returns the sector count. */
            uint32_t sectors = indata ? psp_read32(indata) : 1;
            uint32_t bytes = sectors * 2048;
            if (bytes > outlen) bytes = outlen;
            uint8_t *tmp = (uint8_t *)malloc(bytes ? bytes : 1);
            if (!tmp) { psp_ret(0x80020190); return; }
            psp_threadman_sleep_exact(UMD_READ_US);
            pthread_mutex_lock(&g_io_m);
            int got = raw_read(h, tmp, bytes);
            pthread_mutex_unlock(&g_io_m);
            for (int i = 0; i < got; i++) psp_write8(outdata + (uint32_t)i, tmp[i]);
            free(tmp);
            if (trace)
                psp_log("io: ioctl raw read lba=%llu sectors=%u dt=%llums\n",
                        (unsigned long long)h->lba, sectors,
                        (unsigned long long)(psp_clock_us() - t0) / 1000);
            psp_ret((uint32_t)((got + 2047) / 2048));
            return;
        }
        if (trace)
            psp_log("io: ioctl raw cmd 0x%08X in=0x%08X out=0x%08X/%u lba=%llu (no-op)\n",
                    cmd, indata, outdata, outlen, (unsigned long long)h->lba);
    }
    psp_ret(0);
}

static void hle_Chdir(void) {
    /* DJMAX uses Chdir to point to directory context; our map_path handles absolute paths */
    psp_ret(0);
}

void psp_io_register(void) {
    psp_hle_register(0x109F50BC, "IoFileMgrForUser", "sceIoOpen",        hle_Open);
    psp_hle_register(0x89AA9906, "IoFileMgrForUser", "sceIoOpenAsync",   hle_OpenAsync);
    psp_hle_register(0x810C4BC3, "IoFileMgrForUser", "sceIoClose",       hle_Close);
    psp_hle_register(0xFF5940B6, "IoFileMgrForUser", "sceIoCloseAsync",  hle_CloseAsync);
    psp_hle_register(0x6A638D83, "IoFileMgrForUser", "sceIoRead",        hle_Read);
    psp_hle_register(0xA0B5A7C2, "IoFileMgrForUser", "sceIoReadAsync",   hle_ReadAsync);
    psp_hle_register(0x42EC03AC, "IoFileMgrForUser", "sceIoWrite",       hle_Write);
    psp_hle_register(0x0FACAB19, "IoFileMgrForUser", "sceIoWriteAsync",  hle_WriteAsync);
    psp_hle_register(0x27EB27B8, "IoFileMgrForUser", "sceIoLseek",       hle_Lseek);
    psp_hle_register(0x71B19E77, "IoFileMgrForUser", "sceIoLseekAsync",  hle_LseekAsync);
    psp_hle_register(0xE23EEC33, "IoFileMgrForUser", "sceIoWaitAsync",   hle_WaitAsync);
    psp_hle_register(0x35DBD746, "IoFileMgrForUser", "sceIoWaitAsyncCB", hle_WaitAsync);
    psp_hle_register(0x3251EA56, "IoFileMgrForUser", "sceIoPollAsync",   hle_WaitAsync);
    psp_hle_register(0xACE946E8, "IoFileMgrForUser", "sceIoGetstat",     hle_Getstat);
    psp_hle_register(0xB8A740F4, "IoFileMgrForUser", "sceIoChstat",      hle_Chstat);
    psp_hle_register(0x06A70004, "IoFileMgrForUser", "sceIoMkdir",       hle_Mkdir);
    psp_hle_register(0xF27A9C51, "IoFileMgrForUser", "sceIoRemove",      hle_Remove);
    psp_hle_register(0x1117C65F, "IoFileMgrForUser", "sceIoRmdir",       hle_Rmdir);
    psp_hle_register(0x55F4717D, "IoFileMgrForUser", "sceIoChdir",       hle_Chdir);
    psp_hle_register(0x54F5FB11, "IoFileMgrForUser", "sceIoDevctl",      hle_Devctl);
    psp_hle_register(0x63632449, "IoFileMgrForUser", "sceIoIoctl",       hle_Ioctl);
    psp_hle_register(0x779103A0, "IoFileMgrForUser", "sceIoRename",      hle_Rename);
    psp_hle_register(0xB29DDF9C, "IoFileMgrForUser", "sceIoDopen",       hle_Dopen);
    psp_hle_register(0xE3EB004C, "IoFileMgrForUser", "sceIoDread",       hle_Dread);
    psp_hle_register(0xEB092469, "IoFileMgrForUser", "sceIoDclose",      hle_Dclose);
}

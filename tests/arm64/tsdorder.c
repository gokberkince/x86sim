// iOS 26: a thread's exit runs the destructors of its dynamic pthread keys (pthread_key_create) before those of its
// static keys (pthread_key_init_np), as libpthread's _pthread_tsd_cleanup_new does. dyld counts on that order: the
// destructors of C++ thread_local objects hang off a dynamic key, and the storage of a cached dylib's thread-locals
// is freed through a static key when the dyld cache gave it one.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern int pthread_key_init_np(int key, void (*destructor)(void *));

enum { kStaticKey = 250 };  // a static key nothing in libSystem uses
static char order[32];
static void static_dtor(void *v) { strlcat(order, " static", sizeof order); }
static void dynamic_dtor(void *v) { strlcat(order, " dynamic", sizeof order); }

static pthread_key_t dynamic_key;
static void *thread_main(void *arg) {
    uintptr_t tsd;
    __asm__("mrs %0, TPIDRRO_EL0" : "=r"(tsd));
    ((void **)(tsd & ~0x7ull))[kStaticKey] = (void *)1;  // _pthread_setspecific_direct()
    pthread_setspecific(dynamic_key, (void *)2);
    return NULL;
}

int main(void) {
    pthread_t t;
    if (pthread_key_init_np(kStaticKey, static_dtor) || pthread_key_create(&dynamic_key, dynamic_dtor)) return 2;
    pthread_create(&t, NULL, thread_main, NULL);
    pthread_join(t, NULL);
    fprintf(stderr, "key destructors ran:%s (want dynamic static)\n", order);
    return strcmp(order, " dynamic static") != 0;
}

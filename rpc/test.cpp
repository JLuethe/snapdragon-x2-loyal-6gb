#include "resident.hpp"
#include <cassert>
static int drains = 0, maps = 0, drops = 0;
struct Mock {
    int id;
    bool pinned = false, mapped = false;
    uint64_t last_used = 0;
    size_t size() { return 64; }
    void mmap() {
        assert(!mapped);
        maps++;
        mapped = true;
    }
    void unmap() {
        assert(mapped && drains > 0);
        drops++;
        mapped = false;
    }
};
int main() {
    Mock a{1}, b{2}, c{4}, p{8, true, true};
    std::vector<Mock *> all{&a, &b, &c, &p};
    int seq = 0;
    auto batch = [&](int mask) {
        loyal::resident<Mock>(all, 128, ++seq, [&](auto *m) { return m->id & mask; }, [] { drains++; });
    };
    batch(1);
    batch(2);
    batch(1);
    assert(maps == 2 && !drops && !drains);
    batch(5);
    batch(4);
    assert(a.mapped && !b.mapped && c.mapped && p.mapped && maps == 3 && drops == 1 && drains == 1);
    try {
        batch(7);
        return 1;
    } catch (const std::runtime_error &) {
    }
    assert(maps == 3 && drops == 1 && drains == 1);
}

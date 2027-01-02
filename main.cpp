#define _WIN32_WINNT 0x0A00  // Windows 10

#include "httplib.h"
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <queue>
#include <set>
#include <sstream>
#include <iomanip>
#include <functional>
#include <fstream>
#include <climits>
#include <cstdint>
#include <limits>
#include <filesystem>
#include <tuple>
#include <cstdlib>
#include <cctype>
#include <stdexcept>

static const int DIMS = 16;   // demo vectors
// Doc embeddings dimension is determined at runtime from Ollama's model output

// =====================================================================
//  DATA TYPES
// =====================================================================

struct VectorItem {
    int id;
    std::string metadata;
    std::string category;
    std::vector<float> emb;
};

using DistFn = std::function<float(const std::vector<float>&, const std::vector<float>&)>;

// Small, versioned binary persistence helpers. Lengths are bounded on load so a
// damaged data file cannot trigger unbounded allocations.
namespace persistence {
constexpr uint32_t VECTOR_MAGIC = 0x56464431; // VFD1
constexpr uint32_t DOC_MAGIC    = 0x56464432; // VFD2

template<class T> bool writePod(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return static_cast<bool>(out);
}
template<class T> bool readPod(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}
inline bool writeString(std::ostream& out, const std::string& value) {
    uint64_t n = value.size();
    return writePod(out, n) && (out.write(value.data(), static_cast<std::streamsize>(n)), static_cast<bool>(out));
}
inline bool readString(std::istream& in, std::string& value) {
    uint64_t n = 0;
    if (!readPod(in, n) || n > 64ULL * 1024 * 1024) return false;
    value.resize(static_cast<size_t>(n));
    in.read(value.data(), static_cast<std::streamsize>(n));
    return static_cast<bool>(in);
}
inline bool writeVector(std::ostream& out, const std::vector<float>& values) {
    uint64_t n = values.size();
    if (!writePod(out, n)) return false;
    if (n) out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(n * sizeof(float)));
    return static_cast<bool>(out);
}
inline bool readVector(std::istream& in, std::vector<float>& values) {
    uint64_t n = 0;
    if (!readPod(in, n) || n == 0 || n > 1000000) return false;
    values.resize(static_cast<size_t>(n));
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!in) return false;
    return std::all_of(values.begin(), values.end(), [](float x){ return std::isfinite(x); });
}
inline bool replaceFile(const std::string& temporary, const std::string& target) {
    // Keep the previous complete snapshot until the new file is safely in place.
    const std::string backup = target + ".bak";
    std::error_code ec;
    std::filesystem::remove(backup, ec);
    ec.clear();
    const bool hadTarget = std::filesystem::exists(target, ec) && !ec;
    if (hadTarget) {
        std::filesystem::rename(target, backup, ec);
        if (ec) { std::filesystem::remove(temporary); return false; }
    }
    std::filesystem::rename(temporary, target, ec);
    if (ec) {
        if (hadTarget) {
            std::error_code restoreError;
            std::filesystem::rename(backup, target, restoreError);
        }
        std::filesystem::remove(temporary);
        return false;
    }
    std::filesystem::remove(backup, ec);
    return true;
}
} // namespace persistence


// =====================================================================
//  DISTANCE METRICS
// =====================================================================

float euclidean(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0;
    for (int i = 0; i < (int)a.size(); i++) { float d = a[i]-b[i]; s += d*d; }
    return std::sqrt(s);
}

float cosine(const std::vector<float>& a, const std::vector<float>& b) {
    float dot=0, na=0, nb=0;
    for (int i = 0; i < (int)a.size(); i++) {
        dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i];
    }
    if (na < 1e-9f || nb < 1e-9f) return 1.0f;
    return 1.0f - dot / (std::sqrt(na) * std::sqrt(nb));
}

float manhattan(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0;
    for (int i = 0; i < (int)a.size(); i++) s += std::abs(a[i]-b[i]);
    return s;
}

DistFn getDistFn(const std::string& m) {
    if (m == "cosine")    return cosine;
    if (m == "manhattan") return manhattan;
    return euclidean;
}

// =====================================================================
//  BRUTE FORCE
// =====================================================================

class BruteForce {
public:
    std::vector<VectorItem> items;

    void insert(const VectorItem& v) { items.push_back(v); }

    std::vector<std::pair<float,int>> knn(
        const std::vector<float>& q, int k, DistFn dist)
    {
        std::vector<std::pair<float,int>> r;
        r.reserve(items.size());
        for (auto& v : items) r.push_back({dist(q, v.emb), v.id});
        std::sort(r.begin(), r.end());
        if ((int)r.size() > k) r.resize(k);
        return r;
    }

    void remove(int id) {
        items.erase(std::remove_if(items.begin(), items.end(),
            [id](const VectorItem& v){ return v.id == id; }), items.end());
    }
};

// =====================================================================
//  KD-TREE
// =====================================================================

struct KDNode {
    VectorItem item;
    KDNode* left  = nullptr;
    KDNode* right = nullptr;
    explicit KDNode(const VectorItem& v) : item(v) {}
};

class KDTree {
    KDNode* root = nullptr;
    int dims;

    void destroy(KDNode* n) {
        if (!n) return;
        destroy(n->left);
        destroy(n->right);
        delete n;
    }

    KDNode* ins(KDNode* n, const VectorItem& v, int d) {
        if (!n) return new KDNode(v);
        int ax = d % dims;
        if (v.emb[ax] < n->item.emb[ax]) n->left  = ins(n->left,  v, d+1);
        else                              n->right = ins(n->right, v, d+1);
        return n;
    }

    void knn(KDNode* n, const std::vector<float>& q, int k, int d, DistFn dist,
             std::priority_queue<std::pair<float,int>>& heap, bool axisPruning)
    {
        if (!n) return;
        float dn = dist(q, n->item.emb);
        if ((int)heap.size() < k || dn < heap.top().first) {
            heap.push({dn, n->item.id});
            if ((int)heap.size() > k) heap.pop();
        }
        int ax = d % dims;
        float diff = q[ax] - n->item.emb[ax];
        KDNode* closer  = diff < 0 ? n->left  : n->right;
        KDNode* farther = diff < 0 ? n->right : n->left;
        knn(closer, q, k, d+1, dist, heap, axisPruning);
        if (!axisPruning || (int)heap.size() < k || std::abs(diff) < heap.top().first)
            knn(farther, q, k, d+1, dist, heap, axisPruning);
    }

public:
    explicit KDTree(int d) : dims(d) {}
    KDTree(const KDTree&) = delete;
    KDTree& operator=(const KDTree&) = delete;
    KDTree(KDTree&&) = delete;
    KDTree& operator=(KDTree&&) = delete;
    ~KDTree() { destroy(root); }

    void insert(const VectorItem& v) { root = ins(root, v, 0); }

    std::vector<std::pair<float,int>> knn(
        const std::vector<float>& q, int k, DistFn dist, bool axisPruning = true)
    {
        std::priority_queue<std::pair<float,int>> heap;
        knn(root, q, k, 0, dist, heap, axisPruning);
        std::vector<std::pair<float,int>> r;
        while (!heap.empty()) { r.push_back(heap.top()); heap.pop(); }
        std::sort(r.begin(), r.end());
        return r;
    }

    void rebuild(const std::vector<VectorItem>& items) {
        destroy(root); root = nullptr;
        for (auto& v : items) insert(v);
    }
};

// =====================================================================
//  HNSW — Hierarchical Navigable Small World
// =====================================================================

class HNSW {
    struct Node {
        VectorItem item;
        int maxLyr;
        std::vector<std::vector<int>> nbrs;
    };

    std::unordered_map<int, Node> G;
    int    M, M0, ef_build;
    float  mL;
    int    topLayer = -1;
    int    entryPt  = -1;
    std::mt19937 rng;

    int randLevel() {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        const float sample = std::max(u(rng), std::numeric_limits<float>::epsilon());
        return static_cast<int>(std::floor(-std::log(sample) * mL));
    }

    std::vector<std::pair<float,int>> searchLayer(
        const std::vector<float>& q, int ep, int ef, int lyr, DistFn dist)
    {
        std::unordered_map<int,bool> vis;
        std::priority_queue<std::pair<float,int>,
            std::vector<std::pair<float,int>>, std::greater<>> cands;
        std::priority_queue<std::pair<float,int>> found;

        float d0 = dist(q, G[ep].item.emb);
        vis[ep] = true;
        cands.push({d0, ep});
        found.push({d0, ep});

        while (!cands.empty()) {
            auto [cd, cid] = cands.top(); cands.pop();
            if ((int)found.size() >= ef && cd > found.top().first) break;
            if (lyr >= (int)G[cid].nbrs.size()) continue;
            for (int nid : G[cid].nbrs[lyr]) {
                if (vis[nid] || !G.count(nid)) continue;
                vis[nid] = true;
                float nd = dist(q, G[nid].item.emb);
                if ((int)found.size() < ef || nd < found.top().first) {
                    cands.push({nd, nid});
                    found.push({nd, nid});
                    if ((int)found.size() > ef) found.pop();
                }
            }
        }

        std::vector<std::pair<float,int>> res;
        while (!found.empty()) { res.push_back(found.top()); found.pop(); }
        std::sort(res.begin(), res.end());
        return res;
    }

    // HNSW's diversity heuristic avoids filling a node's neighborhood
    // with many near-duplicates from the same local direction. Candidates
    // arrive sorted by distance from the query/node being connected.
    std::vector<int> selectNbrs(
        const std::vector<std::pair<float,int>>& cands, int maxM, DistFn dist)
    {
        std::vector<int> selected;
        std::set<int> chosen;
        selected.reserve(static_cast<size_t>(maxM));

        for (const auto& candidate : cands) {
            if (!G.count(candidate.second)) continue;
            bool diverse = true;
            for (int selectedId : selected) {
                if (dist(G[candidate.second].item.emb, G[selectedId].item.emb) <
                    candidate.first) {
                    diverse = false;
                    break;
                }
            }
            if (diverse) {
                selected.push_back(candidate.second);
                chosen.insert(candidate.second);
                if (static_cast<int>(selected.size()) == maxM) return selected;
            }
        }

        // If the heuristic found too few diverse neighbors, fill the remaining
        // slots with the closest unselected candidates to preserve degree.
        for (const auto& candidate : cands) {
            if (!G.count(candidate.second) || chosen.count(candidate.second)) continue;
            selected.push_back(candidate.second);
            chosen.insert(candidate.second);
            if (static_cast<int>(selected.size()) == maxM) break;
        }
        return selected;
    }

public:
    HNSW(int m = 16, int efBuild = 200)
        : M(m), M0(2*m), ef_build(efBuild),
          mL(1.0f / std::log((float)m)), rng(42) {}

    void insert(const VectorItem& item, DistFn dist) {
        int id  = item.id;
        int lvl = randLevel();
        G[id]   = {item, lvl, std::vector<std::vector<int>>(lvl + 1)};

        if (entryPt == -1) { entryPt = id; topLayer = lvl; return; }

        int ep = entryPt;
        for (int lc = topLayer; lc > lvl; lc--) {
            if (lc < (int)G[ep].nbrs.size()) {
                auto W = searchLayer(item.emb, ep, 1, lc, dist);
                if (!W.empty()) ep = W[0].second;
            }
        }
        for (int lc = std::min(topLayer, lvl); lc >= 0; lc--) {
            auto W   = searchLayer(item.emb, ep, ef_build, lc, dist);
            int maxM = (lc == 0) ? M0 : M;
            auto sel = selectNbrs(W, maxM, dist);
            G[id].nbrs[lc] = sel;

            for (int nid : sel) {
                if (!G.count(nid)) continue;
                if ((int)G[nid].nbrs.size() <= lc) G[nid].nbrs.resize(lc + 1);
                auto& conn = G[nid].nbrs[lc];
                conn.push_back(id);
                if ((int)conn.size() > maxM) {
                    std::vector<std::pair<float,int>> ds;
                    for (int c : conn) if (G.count(c))
                        ds.push_back({dist(G[nid].item.emb, G[c].item.emb), c});
                    std::sort(ds.begin(), ds.end());
                    conn = selectNbrs(ds, maxM, dist);
                }
            }
            if (!W.empty()) ep = W[0].second;
        }
        if (lvl > topLayer) { topLayer = lvl; entryPt = id; }
    }

    std::vector<std::pair<float,int>> knn(
        const std::vector<float>& q, int k, int ef, DistFn dist)
    {
        if (entryPt == -1) return {};
        int ep = entryPt;
        for (int lc = topLayer; lc > 0; lc--) {
            if (lc < (int)G[ep].nbrs.size()) {
                auto W = searchLayer(q, ep, 1, lc, dist);
                if (!W.empty()) ep = W[0].second;
            }
        }
        auto W = searchLayer(q, ep, std::max(ef, k), 0, dist);
        if ((int)W.size() > k) W.resize(k);
        return W;
    }

    void clear() {
        G.clear();
        topLayer = -1;
        entryPt = -1;
        rng.seed(42);
    }

    void remove(int id) {
        if (!G.count(id)) return;
        for (auto& [nid, nd] : G)
            for (auto& layer : nd.nbrs)
                layer.erase(std::remove(layer.begin(), layer.end(), id), layer.end());
        if (entryPt == id) {
            entryPt = -1;
            for (auto& [nid, nd] : G) if (nid != id) { entryPt = nid; break; }
        }
        G.erase(id);
    }

    struct GraphInfo {
        int topLayer, nodeCount;
        std::vector<int> nodesPerLayer, edgesPerLayer;
        struct NV { int id; std::string metadata, category; int maxLyr; };
        struct EV { int src, dst, lyr; };
        std::vector<NV> nodes;
        std::vector<EV> edges;
    };

    GraphInfo getInfo() {
        GraphInfo gi;
        gi.topLayer  = topLayer;
        gi.nodeCount = (int)G.size();
        int maxL = std::max(topLayer + 1, 1);
        gi.nodesPerLayer.assign(maxL, 0);
        gi.edgesPerLayer.assign(maxL, 0);
        for (auto& [id, nd] : G) {
            gi.nodes.push_back({id, nd.item.metadata, nd.item.category, nd.maxLyr});
            for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
                gi.nodesPerLayer[lc]++;
                if (lc < (int)nd.nbrs.size())
                    for (int nid : nd.nbrs[lc])
                        if (id < nid) {
                            gi.edgesPerLayer[lc]++;
                            gi.edges.push_back({id, nid, lc});
                        }
            }
        }
        return gi;
    }

    size_t size() const { return G.size(); }
};

// =====================================================================
//  VECTOR DATABASE  (demo 16D index)
// =====================================================================

class VectorDB {
    std::unordered_map<int, VectorItem> store;
    const std::string dataFile = "data/demo_vectors.bin";
    bool loadedFromDisk = false;

    void saveLocked() {
        std::filesystem::create_directories("data");
        const std::string temp = dataFile + ".tmp";
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write demo vector database");
        uint64_t count = store.size();
        if (!persistence::writePod(out, persistence::VECTOR_MAGIC) ||
            !persistence::writePod(out, count))
            throw std::runtime_error("Failed writing demo vector database header");
        for (const auto& [id, v] : store) {
            int32_t storedId = id;
            if (!persistence::writePod(out, storedId) ||
                !persistence::writeString(out, v.metadata) ||
                !persistence::writeString(out, v.category) ||
                !persistence::writeVector(out, v.emb))
                throw std::runtime_error("Failed writing demo vector database");
        }
        out.close();
        if (!out || !persistence::replaceFile(temp, dataFile))
            throw std::runtime_error("Failed finalizing demo vector database");
        loadedFromDisk = true;
    }

    void loadFromDisk() {
        // Try the primary snapshot first, then its last known-good backup.
        // Parse into a temporary collection so a corrupt primary cannot leave
        // partially restored records in the live indexes.
        const std::vector<std::string> candidates{dataFile, dataFile + ".bak"};
        for (const auto& source : candidates) {
            std::ifstream in(source, std::ios::binary);
            if (!in) continue;
            uint32_t magic = 0; uint64_t count = 0;
            if (!persistence::readPod(in, magic) || magic != persistence::VECTOR_MAGIC ||
                !persistence::readPod(in, count) || count > 1000000) continue;
            std::vector<VectorItem> loaded;
            bool valid = true;
            for (uint64_t i = 0; i < count; ++i) {
                int32_t id = 0; VectorItem v{};
                if (!persistence::readPod(in, id) ||
                    !persistence::readString(in, v.metadata) ||
                    !persistence::readString(in, v.category) ||
                    !persistence::readVector(in, v.emb) ||
                    static_cast<int>(v.emb.size()) != dims) {
                    valid = false;
                    break;
                }
                v.id = id;
                loaded.push_back(std::move(v));
            }
            if (!valid) continue;
            for (const auto& v : loaded) {
                store[v.id] = v; bf.insert(v); kdt.insert(v); hnsw.insert(v, cosine);
                nextId = std::max(nextId, v.id + 1);
            }
            loadedFromDisk = true;
            return;
        }
    }
    BruteForce bf;
    KDTree     kdt;
    HNSW       hnsw;
    std::mutex mu;
    int nextId = 1;

public:
    const int dims;
    explicit VectorDB(int d) : kdt(d), hnsw(16, 200), dims(d) { loadFromDisk(); }

    bool hasStoredData() const { return loadedFromDisk; }
    void save() { std::lock_guard<std::mutex> lk(mu); saveLocked(); }

    int insert(const std::string& meta, const std::string& cat,
               const std::vector<float>& emb, DistFn dist)
    {
        std::lock_guard<std::mutex> lk(mu);
        VectorItem v{nextId++, meta, cat, emb};
        store[v.id] = v;
        bf.insert(v); kdt.insert(v); hnsw.insert(v, dist);
        saveLocked();
        return v.id;
    }

    bool remove(int id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!store.count(id)) return false;
        store.erase(id); bf.remove(id);
        std::vector<VectorItem> rem;
        for (auto& [i, v] : store) rem.push_back(v);
        kdt.rebuild(rem);
        // Rebuild the graph so entry-point/top-layer metadata and connectivity
        // remain valid even when the deleted node was the entry point.
        hnsw.clear();
        for (const auto& v : rem) hnsw.insert(v, cosine);
        saveLocked();
        return true;
    }

    struct Hit { int id; std::string meta, cat; std::vector<float> emb; float dist; };
    struct SearchOut { std::vector<Hit> hits; long long us; std::string algo, metric; };

    SearchOut search(const std::vector<float>& q, int k,
                     const std::string& metric, const std::string& algo)
    {
        std::lock_guard<std::mutex> lk(mu);
        auto dfn = getDistFn(metric);
        auto t0  = std::chrono::high_resolution_clock::now();

        std::vector<std::pair<float,int>> raw;
        if      (algo == "bruteforce") raw = bf.knn(q, k, dfn);
        else if (algo == "kdtree")     raw = kdt.knn(q, k, dfn, metric != "cosine");
        else                           raw = hnsw.knn(q, k, 50, dfn);

        long long us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - t0).count();

        SearchOut out; out.us = us; out.algo = algo; out.metric = metric;
        for (auto& [d, id] : raw)
            if (store.count(id))
                out.hits.push_back({id, store[id].metadata, store[id].category, store[id].emb, d});
        return out;
    }

    struct BenchOut { long long bfUs, kdUs, hnswUs; int n; };

    BenchOut benchmark(const std::vector<float>& q, int k, const std::string& metric) {
        std::lock_guard<std::mutex> lk(mu);
        auto dfn  = getDistFn(metric);
        auto time = [&](auto fn) -> long long {
            auto t = std::chrono::high_resolution_clock::now();
            fn();
            return std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::high_resolution_clock::now() - t).count();
        };
        return {
            time([&]{ bf.knn(q, k, dfn); }),
            time([&]{ kdt.knn(q, k, dfn, metric != "cosine"); }),
            time([&]{ hnsw.knn(q, k, 50, dfn); }),
            (int)store.size()
        };
    }

    std::vector<VectorItem> all() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<VectorItem> r;
        for (auto& [id, v] : store) r.push_back(v);
        return r;
    }

    HNSW::GraphInfo hnswInfo() {
        std::lock_guard<std::mutex> lk(mu);
        return hnsw.getInfo();
    }

    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return store.size();
    }
};

// =====================================================================
//  JSON HELPERS
// =====================================================================

std::string jS(const std::string& s) {
    static const char* hex = "0123456789abcdef";
    std::string o = "\"";
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (ch < 0x20) {
                    o += "\\u00";
                    o += hex[(ch >> 4) & 0x0f];
                    o += hex[ch & 0x0f];
                } else {
                    o += static_cast<char>(ch);
                }
        }
    }
    return o + '"';
}

std::string jVec(const std::vector<float>& v) {
    std::ostringstream ss; ss << '[';
    for (size_t i = 0; i < v.size(); i++) {
        if (i) ss << ',';
        ss << std::fixed << std::setprecision(4) << v[i];
    }
    return ss.str() + ']';
}

std::vector<float> parseVec(const std::string& s) {
    std::vector<float> v;
    std::istringstream ss(s); std::string t;
    while (std::getline(ss, t, ','))
        try { v.push_back(std::stof(t)); } catch (...) {}
    return v;
}

// Extract a JSON string field value, including standard escapes and UTF-16 escapes.
std::string extractStr(const std::string& body, const std::string& key) {
    size_t p = body.find('"' + key + '"');
    if (p == std::string::npos) return "";
    p = body.find(':', p) + 1;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) p++;
    if (p >= body.size() || body[p] != '"') return "";
    p++;
    std::string result;
    auto hexDigit = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        return -1;
    };
    auto appendUtf8 = [&](unsigned int code) {
        if (code <= 0x7f) result += static_cast<char>(code);
        else if (code <= 0x7ff) {
            result += static_cast<char>(0xc0 | (code >> 6));
            result += static_cast<char>(0x80 | (code & 0x3f));
        } else if (code <= 0xffff) {
            result += static_cast<char>(0xe0 | (code >> 12));
            result += static_cast<char>(0x80 | ((code >> 6) & 0x3f));
            result += static_cast<char>(0x80 | (code & 0x3f));
        } else {
            result += static_cast<char>(0xf0 | (code >> 18));
            result += static_cast<char>(0x80 | ((code >> 12) & 0x3f));
            result += static_cast<char>(0x80 | ((code >> 6) & 0x3f));
            result += static_cast<char>(0x80 | (code & 0x3f));
        }
    };
    while (p < body.size()) {
        if (body[p] == '"') break;
        if (body[p] == '\\' && p + 1 < body.size()) {
            ++p;
            switch (body[p]) {
                case '"':  result += '"'; break;
                case '\\': result += '\\'; break;
                case '/':  result += '/'; break;
                case 'b':  result += '\b'; break;
                case 'f':  result += '\f'; break;
                case 'n':  result += '\n'; break;
                case 'r':  result += '\r'; break;
                case 't':  result += '\t'; break;
                case 'u': {
                    if (p + 4 >= body.size()) return "";
                    unsigned int code = 0;
                    for (int i = 1; i <= 4; ++i) {
                        int digit = hexDigit(body[p + i]);
                        if (digit < 0) return "";
                        code = (code << 4) | static_cast<unsigned int>(digit);
                    }
                    p += 4;
                    if (code >= 0xd800 && code <= 0xdbff &&
                        p + 6 < body.size() && body[p + 1] == '\\' && body[p + 2] == 'u') {
                        unsigned int low = 0;
                        bool validLow = true;
                        for (int i = 3; i <= 6; ++i) {
                            int digit = hexDigit(body[p + i]);
                            if (digit < 0) { validLow = false; break; }
                            low = (low << 4) | static_cast<unsigned int>(digit);
                        }
                        if (validLow && low >= 0xdc00 && low <= 0xdfff) {
                            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                            p += 6;
                        } else {
                            code = 0xfffd;
                        }
                    } else if (code >= 0xdc00 && code <= 0xdfff) {
                        code = 0xfffd;
                    }
                    appendUtf8(code);
                    break;
                }
                default: return "";
            }
        } else {
            result += body[p];
        }
        ++p;
    }
    return result;
}

// Extract a JSON integer field value
int extractInt(const std::string& body, const std::string& key, int def = 0) {
    size_t p = body.find('"' + key + '"');
    if (p == std::string::npos) return def;
    p = body.find(':', p) + 1;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) p++;
    try { return std::stoi(body.substr(p)); } catch (...) { return def; }
}

bool parseBody(const std::string& b, std::string& meta,
               std::string& cat, std::vector<float>& emb)
{
    meta = extractStr(b, "metadata");
    cat  = extractStr(b, "category");
    auto extractArr = [&](const std::string& key) -> std::vector<float> {
        size_t p = b.find('"' + key + '"');
        if (p == std::string::npos) return {};
        p = b.find('[', p);
        if (p == std::string::npos) return {};
        size_t e = b.find(']', p);
        if (e == std::string::npos) return {};
        return parseVec(b.substr(p + 1, e - p - 1));
    };
    emb = extractArr("embedding");
    return !meta.empty() && !emb.empty() &&
        std::all_of(emb.begin(), emb.end(), [](float x){ return std::isfinite(x); });
}

void cors(httplib::Response& res) {
    // The UI and API are served from the same origin. Do not enable wildcard
    // CORS: this service is intentionally local-only and has no authentication.
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Cache-Control", "no-store");
}

// =====================================================================
//  TEXT CHUNKER
// =====================================================================

std::vector<std::string> chunkText(const std::string& text,
                                   int chunkWords = 250, int overlapWords = 30)
{
    std::istringstream ss(text);
    std::vector<std::string> words;
    std::string w;
    while (ss >> w) words.push_back(w);

    if (words.empty()) return {};
    if ((int)words.size() <= chunkWords) return {text};

    std::vector<std::string> chunks;
    int step = chunkWords - overlapWords;
    for (int i = 0; i < (int)words.size(); i += step) {
        int end = std::min(i + chunkWords, (int)words.size());
        std::string chunk;
        for (int j = i; j < end; j++) { if (j > i) chunk += ' '; chunk += words[j]; }
        chunks.push_back(chunk);
        if (end == (int)words.size()) break;
    }
    return chunks;
}

// =====================================================================
//  OLLAMA CLIENT  — wraps local Ollama REST API
//  Install:  https://ollama.com
//  Models:   ollama pull nomic-embed-text
//            ollama pull llama3.2
// =====================================================================

class OllamaClient {
    std::string host;
    int         port;

    // Escape a string for embedding inside a JSON string literal
    std::string esc(const std::string& s) {
        std::string o;
        for (char c : s) {
            if      (c == '"')  o += "\"";
            else if (c == '\\') o += "\\";
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else                o += c;
        }
        return o;
    }

    // Parse {"embedding":[...]} from Ollama /api/embeddings response
    std::vector<float> parseEmbedding(const std::string& body) {
        size_t p = body.find("\"embedding\"");
        if (p == std::string::npos) return {};
        p = body.find('[', p);
        if (p == std::string::npos) return {};
        // Find matching ]  — embeddings can be large (768+ floats)
        size_t e = p + 1, depth = 1;
        while (e < body.size() && depth > 0) {
            if (body[e] == '[') depth++;
            else if (body[e] == ']') depth--;
            e++;
        }
        return parseVec(body.substr(p + 1, e - p - 2));
    }

    // Parse {"response":"..."} from Ollama /api/generate response
    std::string parseResponse(const std::string& body) {
        return extractStr(body, "response");
    }

public:
    std::string embedModel = "nomic-embed-text";
    std::string genModel   = "llama3.2";

    OllamaClient(const std::string& h = "127.0.0.1", int p = 11434)
        : host(h), port(p) {}

    bool isAvailable() {
        httplib::Client cli(host, port);
        cli.set_connection_timeout(2, 0);
        auto res = cli.Get("/api/tags");
        return res && res->status == 200;
    }

    // Returns empty vector if Ollama is not running or model not found
    std::vector<float> embed(const std::string& text) {
        httplib::Client cli(host, port);
        cli.set_connection_timeout(3, 0);
        cli.set_read_timeout(30, 0);
        std::string body = "{\"model\":\"" + embedModel + "\",\"prompt\":\"" + esc(text) + "\"}";
        auto res = cli.Post("/api/embeddings", body, "application/json");
        if (!res || res->status != 200) return {};
        return parseEmbedding(res->body);
    }

    // Returns error string if Ollama is unavailable
    std::string generate(const std::string& prompt) {
        httplib::Client cli(host, port);
        cli.set_connection_timeout(3, 0);
        cli.set_read_timeout(180, 0);   // LLMs can be slow
        std::string body = "{\"model\":\"" + genModel + "\","
                           "\"prompt\":\"" + esc(prompt) + "\","
                           "\"stream\":false,"
                           "\"options\":{\"temperature\":0.1,\"top_p\":0.9,\"num_predict\":512}}";
        auto res = cli.Post("/api/generate", body, "application/json");
        if (!res || res->status != 200)
            return "ERROR: Ollama unavailable. Run: ollama serve";
        return parseResponse(res->body);
    }
};

// Lightweight lexical signal used to rerank the dense candidate pool.
// This is deliberately dependency-free; dense similarity remains the primary signal.
std::vector<std::string> retrievalTokens(const std::string& text) {
    static const std::set<std::string> stop = {
        "the","and","for","that","with","from","this","what","which","when",
        "where","does","how","why","can","should","into","are","was","were",
        "use","using","has","have","its","their","your","about","than","then"
    };
    std::vector<std::string> tokens;
    std::string token;
    auto flush = [&]() {
        if (token.size() > 2 && !stop.count(token)) tokens.push_back(token);
        token.clear();
    };
    for (unsigned char ch : text) {
        if (std::isalnum(ch)) token.push_back(static_cast<char>(std::tolower(ch)));
        else flush();
    }
    flush();
    return tokens;
}

float lexicalCoverage(const std::vector<std::string>& queryTokens,
                      const std::string& title, const std::string& text) {
    if (queryTokens.empty()) return 0.0f;
    const auto titleTokens = retrievalTokens(title);
    const auto bodyTokens = retrievalTokens(text);
    std::set<std::string> titleSet(titleTokens.begin(), titleTokens.end());
    std::set<std::string> bodySet(bodyTokens.begin(), bodyTokens.end());
    float matched = 0.0f;
    for (const auto& token : queryTokens) {
        if (titleSet.count(token)) matched += 1.5f;
        else if (bodySet.count(token)) matched += 1.0f;
    }
    return std::min(1.0f, matched / (1.5f * queryTokens.size()));
}

// =====================================================================
//  DOCUMENT DATABASE  — HNSW over real Ollama embeddings
// =====================================================================

struct DocItem {
    int         id;
    std::string title;
    std::string text;
    std::vector<float> emb;
};

struct DocSearchHit {
    DocItem item;
    float semanticScore = 0.0f;
    float lexicalCoverage = 0.0f;
    float hybridScore = 0.0f;
    float distance = 1.0f;
};

class DocumentDB {
    std::unordered_map<int, DocItem> store;
    const std::string dataFile = "data/documents.bin";
    bool loadedFromDisk = false;

    void saveLocked() {
        std::filesystem::create_directories("data");
        const std::string temp = dataFile + ".tmp";
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write document database");
        uint64_t count = store.size();
        if (!persistence::writePod(out, persistence::DOC_MAGIC) ||
            !persistence::writePod(out, count))
            throw std::runtime_error("Failed writing document database header");
        for (const auto& [id, doc] : store) {
            int32_t storedId = id;
            if (!persistence::writePod(out, storedId) ||
                !persistence::writeString(out, doc.title) ||
                !persistence::writeString(out, doc.text) ||
                !persistence::writeVector(out, doc.emb))
                throw std::runtime_error("Failed writing document database");
        }
        out.close();
        if (!out || !persistence::replaceFile(temp, dataFile))
            throw std::runtime_error("Failed finalizing document database");
        loadedFromDisk = true;
    }

    void loadFromDisk() {
        // Parse a complete snapshot before publishing it; if the primary is
        // missing or corrupt, try the last known-good backup.
        const std::vector<std::string> candidates{dataFile, dataFile + ".bak"};
        for (const auto& source : candidates) {
            std::ifstream in(source, std::ios::binary);
            if (!in) continue;
            uint32_t magic = 0; uint64_t count = 0;
            if (!persistence::readPod(in, magic) || magic != persistence::DOC_MAGIC ||
                !persistence::readPod(in, count) || count > 1000000) continue;
            std::vector<DocItem> loaded;
            int loadedDims = 0;
            bool valid = true;
            for (uint64_t i = 0; i < count; ++i) {
                int32_t id = 0; DocItem doc{};
                if (!persistence::readPod(in, id) ||
                    !persistence::readString(in, doc.title) ||
                    !persistence::readString(in, doc.text) ||
                    !persistence::readVector(in, doc.emb)) {
                    valid = false;
                    break;
                }
                if (loadedDims == 0) loadedDims = static_cast<int>(doc.emb.size());
                if (static_cast<int>(doc.emb.size()) != loadedDims) {
                    valid = false;
                    break;
                }
                doc.id = id;
                loaded.push_back(std::move(doc));
            }
            if (!valid) continue;
            dims = loadedDims;
            for (const auto& doc : loaded) {
                store[doc.id] = doc;
                VectorItem vi{doc.id, doc.title, "doc", doc.emb};
                hnsw.insert(vi, cosine); bf.insert(vi);
                nextId = std::max(nextId, doc.id + 1);
            }
            loadedFromDisk = true;
            return;
        }
    }
    HNSW       hnsw;
    BruteForce bf;       // brute force fallback for small sets
    std::mutex mu;
    int nextId = 1;
    int dims   = 0;      // determined from first inserted embedding

public:
    DocumentDB() : hnsw(16, 200) { loadFromDisk(); }
    bool hasStoredData() const { return loadedFromDisk; }

    // Validate every chunk before mutating the database, then commit them together.
    std::vector<int> insertMany(
        const std::vector<std::tuple<std::string, std::string, std::vector<float>>>& pending)
    {
        if (pending.empty()) return {};
        std::lock_guard<std::mutex> lk(mu);
        const size_t expectedDims = dims == 0 ? std::get<2>(pending.front()).size() : static_cast<size_t>(dims);
        if (expectedDims == 0) return {};
        for (const auto& entry : pending) {
            const auto& emb = std::get<2>(entry);
            if (emb.size() != expectedDims ||
                !std::all_of(emb.begin(), emb.end(), [](float x){ return std::isfinite(x); }))
                return {};
        }
        if (dims == 0) dims = static_cast<int>(expectedDims);
        std::vector<int> ids;
        ids.reserve(pending.size());
        for (const auto& entry : pending) {
            DocItem item{nextId++, std::get<0>(entry), std::get<1>(entry), std::get<2>(entry)};
            store[item.id] = item;
            VectorItem vi{item.id, item.title, "doc", item.emb};
            hnsw.insert(vi, cosine); bf.insert(vi);
            ids.push_back(item.id);
        }
        saveLocked();
        return ids;
    }

    // Hybrid retrieval: retrieve a wider dense candidate pool, then rerank it
    // using cosine similarity plus title/body lexical coverage. The detailed
    // form powers the read-only Inspector API; search() preserves the legacy
    // pair<distance, DocItem> response used by existing callers.
    std::vector<DocSearchHit> inspect(
        const std::vector<float>& q, int k, const std::string& queryText)
    {
        std::lock_guard<std::mutex> lk(mu);
        if (store.empty() || q.size() != static_cast<size_t>(dims) ||
            !std::all_of(q.begin(), q.end(), [](float x){ return std::isfinite(x); })) return {};

        const int candidateCount = std::min<int>(static_cast<int>(store.size()),
                                                  std::max(80, k * 20));
        // Exact search is affordable for small corpora; HNSW is used at scale.
        auto raw = (store.size() <= 256)
                   ? bf.knn(q, candidateCount, cosine)
                   : hnsw.knn(q, candidateCount, std::max(200, candidateCount * 2), cosine);

        const auto queryTokens = retrievalTokens(queryText);
        std::vector<DocSearchHit> ranked;
        ranked.reserve(raw.size());
        for (const auto& [denseDistance, id] : raw) {
            auto it = store.find(id);
            if (it == store.end()) continue;
            const float semantic = std::clamp(1.0f - denseDistance, 0.0f, 1.0f);
            const float lexical = lexicalCoverage(queryTokens, it->second.title, it->second.text);
            const float score = 0.78f * semantic + 0.22f * lexical;
            ranked.push_back({it->second, semantic, lexical, score, 1.0f - score});
        }
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& a, const auto& b){ return a.hybridScore > b.hybridScore; });
        if (static_cast<int>(ranked.size()) > k) ranked.resize(k);
        return ranked;
    }

    std::vector<std::pair<float, DocItem>> search(
        const std::vector<float>& q, int k, const std::string& queryText)
    {
        const auto detailed = inspect(q, k, queryText);
        std::vector<std::pair<float, DocItem>> out;
        out.reserve(detailed.size());
        for (const auto& hit : detailed) out.push_back({hit.distance, hit.item});
        return out;
    }

    bool remove(int id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!store.count(id)) return false;
        store.erase(id); bf.remove(id);
        hnsw.clear();
        for (const auto& [docId, doc] : store) {
            VectorItem vi{doc.id, doc.title, "doc", doc.emb};
            hnsw.insert(vi, cosine);
        }
        saveLocked();
        return true;
    }

    std::vector<DocItem> all() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<DocItem> r;
        for (auto& [id, v] : store) r.push_back(v);
        return r;
    }

    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return store.size();
    }

    int getDims() { std::lock_guard<std::mutex> lk(mu); return dims; }
};

// =====================================================================
//  DEMO DATA  (16D categorical vectors)
// =====================================================================

void loadDemo(VectorDB& db) {
    auto dist = getDistFn("cosine");
    // Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
    db.insert("Linked List: nodes connected by pointers", "cs",
        {0.90f,0.85f,0.72f,0.68f,0.12f,0.08f,0.15f,0.10f,0.05f,0.08f,0.06f,0.09f,0.07f,0.11f,0.08f,0.06f}, dist);
    db.insert("Binary Search Tree: O(log n) search and insert", "cs",
        {0.88f,0.82f,0.78f,0.74f,0.15f,0.10f,0.08f,0.12f,0.06f,0.07f,0.08f,0.05f,0.09f,0.06f,0.07f,0.10f}, dist);
    db.insert("Dynamic Programming: memoization overlapping subproblems", "cs",
        {0.82f,0.76f,0.88f,0.80f,0.20f,0.18f,0.12f,0.09f,0.07f,0.06f,0.08f,0.07f,0.08f,0.09f,0.06f,0.07f}, dist);
    db.insert("Graph BFS and DFS: breadth and depth first traversal", "cs",
        {0.85f,0.80f,0.75f,0.82f,0.18f,0.14f,0.10f,0.08f,0.06f,0.09f,0.07f,0.06f,0.10f,0.08f,0.09f,0.07f}, dist);
    db.insert("Hash Table: O(1) lookup with collision chaining", "cs",
        {0.87f,0.78f,0.70f,0.76f,0.13f,0.11f,0.09f,0.14f,0.08f,0.07f,0.06f,0.08f,0.07f,0.10f,0.08f,0.09f}, dist);
    db.insert("Calculus: derivatives integrals and limits", "math",
        {0.12f,0.15f,0.18f,0.10f,0.91f,0.86f,0.78f,0.72f,0.08f,0.06f,0.07f,0.09f,0.07f,0.08f,0.06f,0.10f}, dist);
    db.insert("Linear Algebra: matrices eigenvalues eigenvectors", "math",
        {0.20f,0.18f,0.15f,0.12f,0.88f,0.90f,0.82f,0.76f,0.09f,0.07f,0.08f,0.06f,0.10f,0.07f,0.08f,0.09f}, dist);
    db.insert("Probability: distributions random variables Bayes theorem", "math",
        {0.15f,0.12f,0.20f,0.18f,0.84f,0.80f,0.88f,0.82f,0.07f,0.08f,0.06f,0.10f,0.09f,0.06f,0.09f,0.08f}, dist);
    db.insert("Number Theory: primes modular arithmetic RSA cryptography", "math",
        {0.22f,0.16f,0.14f,0.20f,0.80f,0.85f,0.76f,0.90f,0.08f,0.09f,0.07f,0.06f,0.08f,0.10f,0.07f,0.06f}, dist);
    db.insert("Combinatorics: permutations combinations generating functions", "math",
        {0.18f,0.20f,0.16f,0.14f,0.86f,0.78f,0.84f,0.80f,0.06f,0.07f,0.09f,0.08f,0.06f,0.09f,0.10f,0.07f}, dist);
    db.insert("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
        {0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.90f,0.86f,0.78f,0.72f,0.08f,0.06f,0.09f,0.07f}, dist);
    db.insert("Sushi: vinegared rice raw fish and nori rolls", "food",
        {0.06f,0.08f,0.07f,0.09f,0.09f,0.06f,0.08f,0.07f,0.86f,0.90f,0.82f,0.76f,0.07f,0.09f,0.06f,0.08f}, dist);
    db.insert("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
        {0.09f,0.07f,0.06f,0.08f,0.08f,0.09f,0.07f,0.06f,0.82f,0.78f,0.90f,0.84f,0.09f,0.07f,0.08f,0.06f}, dist);
    db.insert("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
        {0.07f,0.09f,0.08f,0.06f,0.06f,0.07f,0.09f,0.08f,0.78f,0.82f,0.86f,0.90f,0.06f,0.08f,0.07f,0.09f}, dist);
    db.insert("Croissant: laminated pastry with buttery flaky layers", "food",
        {0.06f,0.07f,0.10f,0.09f,0.10f,0.06f,0.07f,0.10f,0.85f,0.80f,0.76f,0.82f,0.09f,0.07f,0.10f,0.06f}, dist);
    db.insert("Basketball: fast-paced shooting dribbling slam dunks", "sports",
        {0.09f,0.07f,0.08f,0.10f,0.08f,0.09f,0.07f,0.06f,0.08f,0.07f,0.09f,0.06f,0.91f,0.85f,0.78f,0.72f}, dist);
    db.insert("Football: tackles touchdowns field goals and strategy", "sports",
        {0.07f,0.09f,0.06f,0.08f,0.09f,0.07f,0.10f,0.08f,0.07f,0.09f,0.08f,0.07f,0.87f,0.89f,0.82f,0.76f}, dist);
    db.insert("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
        {0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.09f,0.06f,0.07f,0.08f,0.83f,0.80f,0.88f,0.82f}, dist);
    db.insert("Chess: openings endgames tactics strategic board game", "sports",
        {0.25f,0.20f,0.22f,0.18f,0.22f,0.18f,0.20f,0.15f,0.06f,0.08f,0.07f,0.09f,0.80f,0.84f,0.78f,0.90f}, dist);
    db.insert("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
        {0.06f,0.08f,0.07f,0.09f,0.08f,0.06f,0.09f,0.07f,0.10f,0.08f,0.06f,0.07f,0.85f,0.82f,0.86f,0.80f}, dist);
}

// =====================================================================
//  HTTP SERVER
// =====================================================================

int main() {
    VectorDB   db(DIMS);
    DocumentDB docDB;
    std::string ollamaHost = "127.0.0.1";
    const char* envHost = std::getenv("OLLAMA_HOST");
if (envHost && std::string(envHost) != "") ollamaHost = envHost;
OllamaClient ollama(ollamaHost, 11434);

    if (!db.hasStoredData()) {
        loadDemo(db);
        db.save();
    }

    // Check Ollama at startup (non-fatal)
    bool ollamaUp = ollama.isAvailable();
    std::cout << "=== VectorDB Engine ===" << std::endl;
    std::cout << "http://localhost:8080" << std::endl;
    std::cout << db.size() << " demo vectors | " << DIMS << " dims | HNSW+KD-Tree+BruteForce" << std::endl;
    std::cout << "Ollama: " << (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)") << std::endl;
    if (ollamaUp) std::cout << "  embed model: " << ollama.embedModel
                            << "  gen model: "   << ollama.genModel << std::endl;

    httplib::Server svr;
    svr.set_payload_max_length(1024 * 1024);
    svr.set_read_timeout(30, 0);
    // LLM generation can be slow on CPU-only hosts.
    svr.set_write_timeout(180, 0);

    const char* publicDemoEnv = std::getenv("PUBLIC_DEMO");
    const bool publicDemo = publicDemoEnv && std::string(publicDemoEnv) == "true";

    // Public demo is read-only: block every state-changing HTTP method.
    // This is enforced server-side, not merely by hiding UI controls.
    svr.set_pre_routing_handler([publicDemo](const httplib::Request& req, httplib::Response& res) {
        // These POST routes are read-only queries. Keep them available in the
        // public demo while blocking every state-changing method and POST route.
        const bool readOnlyPost =
            req.method == "POST" &&
            (req.path == "/doc/search" || req.path == "/doc/ask" ||
             req.path == "/doc/inspect");
        const bool mutationMethod =
            req.method == "PUT" || req.method == "PATCH" || req.method == "DELETE" ||
            (req.method == "POST" && !readOnlyPost);
        if (publicDemo && mutationMethod) {
            res.status = 403;
            res.set_content("{\"error\":\"This public demo is read-only.\"}", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }

        // Keep the local-development origin guard outside public-demo mode.
        if (!publicDemo) {
            const auto origin = req.get_header_value("Origin");
            if (!origin.empty() &&
                origin != "http://localhost:8080" &&
                origin != "http://127.0.0.1:8080") {
                res.status = 403;
                res.set_content("{\"error\":\"cross-origin requests are not allowed\"}", "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    // Same-origin UI does not require CORS. This route only answers local preflight.
    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        cors(res); res.status = 204;
    });

    // ── DEMO VECTOR ENDPOINTS ─────────────────────────────────────────

    svr.Get("/search", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        auto q = parseVec(req.get_param_value("v"));
        if ((int)q.size() != DIMS ||
            !std::all_of(q.begin(), q.end(), [](float x){ return std::isfinite(x); })) {
            res.status = 400;
            res.set_content("{\"error\":\"expected a finite " + std::to_string(DIMS) + "D vector\"}",
                            "application/json"); return;
        }
        int k = 5;
        try { k = std::stoi(req.get_param_value("k")); } catch (...) {}
        k = std::clamp(k, 1, 100);
        auto metric = req.get_param_value("metric"); if (metric.empty()) metric = "cosine";
        auto algo   = req.get_param_value("algo");   if (algo.empty())   algo   = "hnsw";

        auto out = db.search(q, k, metric, algo);
        std::ostringstream ss;
        ss << "{\"results\":[";
        for (size_t i = 0; i < out.hits.size(); i++) {
            if (i) ss << ',';
            auto& h = out.hits[i];
            ss << "{\"id\":"        << h.id
               << ",\"metadata\":"  << jS(h.meta)
               << ",\"category\":"  << jS(h.cat)
               << ",\"distance\":"  << std::fixed << std::setprecision(6) << h.dist
               << ",\"embedding\":" << jVec(h.emb) << '}';
        }
        ss << "],\"latencyUs\":" << out.us
           << ",\"algo\":"       << jS(out.algo)
           << ",\"metric\":"     << jS(out.metric) << '}';
        res.set_content(ss.str(), "application/json");
    });

    svr.Post("/insert", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        std::string meta, cat; std::vector<float> emb;
        if (!parseBody(req.body, meta, cat, emb) || (int)emb.size() != DIMS) {
            res.status = 400;
            res.set_content("{\"error\":\"invalid body: metadata and a finite 16D embedding are required\"}", "application/json"); return;
        }
        int id = db.insert(meta, cat, emb, getDistFn("cosine"));
        res.set_content("{\"id\":" + std::to_string(id) + "}", "application/json");
    });

    svr.Delete(R"(/delete/(\d+))", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        int id  = std::stoi(req.matches[1]);
        bool ok = db.remove(id);
        res.set_content("{\"ok\":" + std::string(ok ? "true" : "false") + "}",
                        "application/json");
    });

    svr.Get("/items", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        auto items = db.all();
        std::ostringstream ss; ss << '[';
        for (size_t i = 0; i < items.size(); i++) {
            if (i) ss << ',';
            auto& v = items[i];
            ss << "{\"id\":"        << v.id
               << ",\"metadata\":"  << jS(v.metadata)
               << ",\"category\":"  << jS(v.category)
               << ",\"embedding\":" << jVec(v.emb) << '}';
        }
        ss << ']';
        res.set_content(ss.str(), "application/json");
    });

    svr.Get("/benchmark", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        auto q = parseVec(req.get_param_value("v"));
        if ((int)q.size() != DIMS ||
            !std::all_of(q.begin(), q.end(), [](float x){ return std::isfinite(x); })) {
            res.status = 400;
            res.set_content("{\"error\":\"expected a finite " + std::to_string(DIMS) + "D vector\"}",
                            "application/json"); return;
        }
        int k = 5; try { k = std::stoi(req.get_param_value("k")); } catch (...) {}
        k = std::clamp(k, 1, 100);
        auto metric = req.get_param_value("metric"); if (metric.empty()) metric = "cosine";
        auto b = db.benchmark(q, k, metric);
        std::ostringstream ss;
        ss << "{\"bruteforceUs\":" << b.bfUs << ",\"kdtreeUs\":" << b.kdUs
           << ",\"hnswUs\":"       << b.hnswUs << ",\"itemCount\":" << b.n << '}';
        res.set_content(ss.str(), "application/json");
    });

    svr.Get("/hnsw-info", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        auto gi = db.hnswInfo();
        std::ostringstream ss;
        ss << "{\"topLayer\":" << gi.topLayer << ",\"nodeCount\":" << gi.nodeCount
           << ",\"nodesPerLayer\":[";
        for (size_t i = 0; i < gi.nodesPerLayer.size(); i++) {
            if (i) ss << ',';
            ss << gi.nodesPerLayer[i];
        }
        ss << "],\"edgesPerLayer\":[";
        for (size_t i = 0; i < gi.edgesPerLayer.size(); i++) {
            if (i) ss << ',';
            ss << gi.edgesPerLayer[i];
        }
        ss << "],\"nodes\":[";
        for (size_t i = 0; i < gi.nodes.size(); i++) {
            if (i) ss << ',';
            auto& n = gi.nodes[i];
            ss << "{\"id\":" << n.id << ",\"metadata\":" << jS(n.metadata)
               << ",\"category\":" << jS(n.category) << ",\"maxLyr\":" << n.maxLyr << '}';
        }
        ss << "],\"edges\":[";
        for (size_t i = 0; i < gi.edges.size(); i++) {
            if (i) ss << ',';
            auto& e = gi.edges[i];
            ss << "{\"src\":" << e.src << ",\"dst\":" << e.dst << ",\"lyr\":" << e.lyr << '}';
        }
        ss << "]}";
        res.set_content(ss.str(), "application/json");
    });

    // ── DOCUMENT + RAG ENDPOINTS ──────────────────────────────────────

    // POST /doc/insert  {"title":"...","text":"..."}
    // Chunks the text, embeds each chunk via Ollama, stores in DocumentDB
    svr.Post("/doc/insert", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        auto title = extractStr(req.body, "title");
        auto text  = extractStr(req.body, "text");
        if (title.empty() || text.empty()) {
            res.set_content("{\"error\":\"need title and text\"}", "application/json"); return;
        }

        auto chunks = chunkText(text, 250, 30);
        if (chunks.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"document contains no text\"}", "application/json");
            return;
        }
        std::vector<std::tuple<std::string, std::string, std::vector<float>>> pending;
        pending.reserve(chunks.size());
        for (int i = 0; i < static_cast<int>(chunks.size()); i++) {
            auto emb = ollama.embed(chunks[i]);
            if (emb.empty()) {
                res.status = 503;
                res.set_content("{\"error\":\"Embedding failed; no document chunks were stored. Check Ollama and nomic-embed-text.\"}", "application/json");
                return;
            }
            std::string chunkTitle = (chunks.size() > 1)
                ? title + " [" + std::to_string(i+1) + "/" + std::to_string(chunks.size()) + "]"
                : title;
            pending.emplace_back(chunkTitle, chunks[i], std::move(emb));
        }
        auto ids = docDB.insertMany(pending);
        if (ids.size() != chunks.size()) {
            res.status = 400;
            res.set_content("{\"error\":\"Embedding dimensions do not match the existing document index; no chunks were stored.\"}", "application/json");
            return;
        }

        std::ostringstream ss;
        ss << "{\"ids\":[";
        for (size_t i = 0; i < ids.size(); i++) { if (i) ss << ','; ss << ids[i]; }
        ss << "],\"chunks\":" << chunks.size()
           << ",\"dims\":"    << docDB.getDims() << '}';
        res.set_content(ss.str(), "application/json");
    });

    // DELETE /doc/delete/123
    svr.Delete(R"(/doc/delete/(\d+))", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        int id  = std::stoi(req.matches[1]);
        bool ok = docDB.remove(id);
        res.set_content("{\"ok\":" + std::string(ok ? "true" : "false") + "}",
                        "application/json");
    });

    // GET /doc/list
    svr.Get("/doc/list", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        auto docs = docDB.all();
        std::ostringstream ss; ss << '[';
        for (size_t i = 0; i < docs.size(); i++) {
            if (i) ss << ',';
            // Truncate text preview to 120 chars
            std::string preview = docs[i].text.substr(0, 120);
            if (docs[i].text.size() > 120) preview += "…";
            ss << "{\"id\":" << docs[i].id
               << ",\"title\":" << jS(docs[i].title)
               << ",\"preview\":" << jS(preview)
               << ",\"words\":"  << (int)std::count(docs[i].text.begin(), docs[i].text.end(), ' ') + 1
               << '}';
        }
        ss << ']';
        res.set_content(ss.str(), "application/json");
    });

    // POST /doc/inspect {"question":"...","k":3}
    // Read-only diagnostic endpoint: exposes the hybrid retrieval score components.
    svr.Post("/doc/inspect", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        auto question = extractStr(req.body, "question");
        int k = std::clamp(extractInt(req.body, "k", 3), 1, 20);
        if (question.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"need question\"}", "application/json");
            return;
        }

        auto qEmb = ollama.embed(question);
        if (qEmb.empty()) {
            res.status = 503;
            res.set_content("{\"error\":\"Ollama unavailable\"}", "application/json");
            return;
        }

        const auto hits = docDB.inspect(qEmb, k, question);
        std::ostringstream ss;
        ss << "{\"contexts\":[";
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i) ss << ',';
            ss << "{\"id\":" << hits[i].item.id
               << ",\"title\":" << jS(hits[i].item.title)
               << ",\"text\":" << jS(hits[i].item.text)
               << ",\"semanticScore\":" << std::fixed << std::setprecision(4) << hits[i].semanticScore
               << ",\"lexicalCoverage\":" << hits[i].lexicalCoverage
               << ",\"hybridScore\":" << hits[i].hybridScore
               << ",\"distance\":" << hits[i].distance << '}';
        }
        ss << "]}";
        res.set_content(ss.str(), "application/json");
    });

    // POST /doc/search {"question":"...","k":3}
    // Fast retrieval for the UI visualizer
    svr.Post("/doc/search", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        auto question = extractStr(req.body, "question");
        int  k        = std::clamp(extractInt(req.body, "k", 3), 1, 20);
        if (question.empty()) {
            res.set_content("{\"error\":\"need question\"}", "application/json"); return;
        }

        auto qEmb = ollama.embed(question);
        if (qEmb.empty()) {
            res.set_content("{\"error\":\"Ollama unavailable\"}", "application/json"); return;
        }

        auto hits = docDB.search(qEmb, k, question);

        std::ostringstream ss;
        ss << "{\"contexts\":[";
        for (size_t i = 0; i < hits.size(); i++) {
            if (i) ss << ',';
            ss << "{\"id\":"       << hits[i].second.id
               << ",\"title\":"    << jS(hits[i].second.title)
               << ",\"distance\":" << std::fixed << std::setprecision(4) << hits[i].first << '}';
        }
        ss << "]}";
        res.set_content(ss.str(), "application/json");
    });

    // POST /doc/ask  {"question":"...","k":3}
    // Full RAG pipeline: embed → retrieve → generate
    svr.Post("/doc/ask", [&](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        auto question = extractStr(req.body, "question");
        int  k        = std::clamp(extractInt(req.body, "k", 3), 1, 20);
        if (question.empty()) {
            res.set_content("{\"error\":\"need question\"}", "application/json"); return;
        }

        // Step 1: embed the question
        auto qEmb = ollama.embed(question);
        if (qEmb.empty()) {
            res.set_content("{\"error\":\"Ollama unavailable\"}", "application/json"); return;
        }

        // Step 2: retrieve top-k relevant chunks
        auto hits = docDB.search(qEmb, k, question);

        // No evidence means no generation call: return the documented abstention
        // while preserving the existing response schema.
        if (hits.empty()) {
            std::ostringstream empty;
            empty << "{\"answer\":" << jS("I could not find that information in the indexed documents.")
                  << ",\"model\":" << jS(ollama.genModel)
                  << ",\"contexts\":[],\"docCount\":" << docDB.size() << '}';
            res.set_content(empty.str(), "application/json");
            return;
        }

        // Step 3: build prompt
        std::ostringstream ctx;
        for (int i = 0; i < (int)hits.size(); i++) {
            ctx << "[" << (i+1) << "] " << hits[i].second.title << ":\n"
                << hits[i].second.text << "\n\n";
        }
        std::string prompt =
            "You are a precise retrieval-grounded assistant. Answer using ONLY facts "
            "supported by the supplied passages. Do not use outside knowledge to fill "
            "gaps and do not invent names, numbers, steps, or API behavior. "
            "If the passages do not contain enough evidence, say exactly: "
            "I could not find that information in the indexed documents. "
            "Be concise but complete. Explain the relevant mechanism in clear steps "
            "when the question asks how something works. Cite supporting passage "
            "numbers inline like [1] or [2].\n\n"
            "Retrieved passages:\n" + ctx.str() +
            "Question: " + question + "\n\n"
            "Evidence-based answer:";

        // Step 4: generate answer
        auto answer = ollama.generate(prompt);

        // Step 5: return everything
        std::ostringstream ss;
        ss << "{\"answer\":" << jS(answer)
           << ",\"model\":"  << jS(ollama.genModel)
           << ",\"contexts\":[";
        for (size_t i = 0; i < hits.size(); i++) {
            if (i) ss << ',';
            ss << "{\"id\":"       << hits[i].second.id
               << ",\"title\":"    << jS(hits[i].second.title)
               << ",\"text\":"     << jS(hits[i].second.text)
               << ",\"distance\":" << std::fixed << std::setprecision(4) << hits[i].first << '}';
        }
        ss << "],\"docCount\":" << docDB.size() << '}';
        res.set_content(ss.str(), "application/json");
    });

    // Liveness probe: this process is running even if Ollama is temporarily down.
    svr.Get("/healthz", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    // Readiness probe: require the Ollama service before accepting RAG traffic.
    svr.Get("/readyz", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        const bool up = ollama.isAvailable();
        if (!up) res.status = 503;
        res.set_content("{\"ready\":" + std::string(up ? "true" : "false") + "}", "application/json");
    });

    // GET /status
    svr.Get("/status", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        bool up = ollama.isAvailable();
        std::ostringstream ss;
        ss << "{\"ollamaAvailable\":"  << (up ? "true" : "false")
           << ",\"embedModel\":"       << jS(ollama.embedModel)
           << ",\"genModel\":"         << jS(ollama.genModel)
           << ",\"docCount\":"         << docDB.size()
           << ",\"docDims\":"          << docDB.getDims()
           << ",\"readOnly\":"         << (publicDemo ? "true" : "false")
           << ",\"demoDims\":"         << DIMS
           << ",\"demoCount\":"        << db.size() << '}';
        res.set_content(ss.str(), "application/json");
    });

    svr.Get("/stats", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        std::ostringstream ss;
        ss << "{\"count\":"      << db.size()
           << ",\"dims\":"       << DIMS
           << ",\"algorithms\":[\"bruteforce\",\"kdtree\",\"hnsw\"]"
           << ",\"metrics\":[\"euclidean\",\"cosine\",\"manhattan\"]}";
        res.set_content(ss.str(), "application/json");
    });

    // GET /metrics — lightweight Prometheus text exposition for scraping.
    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        cors(res);
        const bool ollamaUp = ollama.isAvailable();
        std::ostringstream ss;
        ss << "# HELP vectorforge_demo_vectors Current number of demo vectors.\n"
           << "# TYPE vectorforge_demo_vectors gauge\n"
           << "vectorforge_demo_vectors " << db.size() << "\n"
           << "# HELP vectorforge_document_chunks Current number of indexed document chunks.\n"
           << "# TYPE vectorforge_document_chunks gauge\n"
           << "vectorforge_document_chunks " << docDB.size() << "\n"
           << "# HELP vectorforge_document_embedding_dimensions Document index embedding dimension.\n"
           << "# TYPE vectorforge_document_embedding_dimensions gauge\n"
           << "vectorforge_document_embedding_dimensions " << docDB.getDims() << "\n"
           << "# HELP vectorforge_ollama_available Whether Ollama is reachable.\n"
           << "# TYPE vectorforge_ollama_available gauge\n"
           << "vectorforge_ollama_available " << (ollamaUp ? 1 : 0) << "\n"
           << "# HELP vectorforge_read_only Whether public-demo write protection is enabled.\n"
           << "# TYPE vectorforge_read_only gauge\n"
           << "vectorforge_read_only " << (publicDemo ? 1 : 0) << "\n";
        res.set_content(ss.str(), "text/plain; version=0.0.4; charset=utf-8");
    });

    // Serve index.html
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        std::ifstream f("index.html");
        if (!f.is_open()) { res.status = 404; return; }
        res.set_content(
            std::string(std::istreambuf_iterator<char>(f),
                        std::istreambuf_iterator<char>()),
            "text/html");
    });

    const char* bindEnv = std::getenv("SERVER_HOST");
    const std::string bindHost = (bindEnv && *bindEnv) ? bindEnv : "127.0.0.1";
    int port = 8080;
    const char* portEnv = std::getenv("PORT");
    if (portEnv && *portEnv) {
        try { port = std::stoi(portEnv); }
        catch (...) { throw std::runtime_error("Invalid PORT environment variable"); }
    }
    std::cout << "Binding HTTP server to " << bindHost << ":" << port << std::endl;
    svr.listen(bindHost, port);
    return 0;
}

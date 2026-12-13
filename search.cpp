#include "history.hpp"
#include <omp.h>

// Насколько похожи истории двух покупателей.
struct Peer {
    int shared = 0, anchor_time = NEVER, latest = NEVER, overlap = 0;
    float weight = 0, rare = 0, intent = 0, sync = 0, outside = 0;
};

// Что делали похожие покупатели с конкретным объявлением.
struct Vote {
    int item, last_user = -1, count = 0, repeated = 0, messages = 0, saves = 0;
    int closest = NEVER, max_shared = 0, similar_time = 0, early = 0;
    float mass = 0, peak = 0, rare = 0, others = 0, paid = 0, shared = 0;
    float nearby = 0, anchor = 0, after = 0, before = 0, intent = 0, sync = 0;
};

struct Search {
    const History& h;
    // mine и slot хранят индексы в past и votes. Если записи нет, индекс равен -1.
    vector<int> mine, slot, seen, neighbors;
    vector<Peer> peer;
    vector<Interest> past, region, local;
    vector<Vote> votes;
    Interest buyer, group;
    int anchor, user, category;

    explicit Search(const History& history)
        : h(history), mine(h.start.size(), -1), slot(h.n, -1), peer(h.users),
          region(h.places), local(h.places) {}

    void profile() {
        int position = 0, in_group = 0;
        for (int i = h.stop[user] - 1; i >= h.offset[user]; --i) {
            int j = h.item[i], t = h.age(i), a = h.action[i];
            int gap = i + 1 == h.stop[user] ? 0 : h.pause(user, i);
            if (mine[j] < 0) {
                mine[j] = past.size();
                past.emplace_back();
                seen.push_back(j);
            }
            buyer.add(t, a, gap, ++position);
            past[mine[j]].add(t, a, gap, position);
            if (j >= h.n) continue;
            region[h.city[j]].add(t, a, gap, position);
            if (h.category[j] == category) {
                group.add(t, a, gap, ++in_group);
                local[h.city[j]].add(t, a, gap, in_group);
            }
        }
    }

    List similar_users() {
        for (int j : seen) {
            const Interest& s = past[mine[j]];
            int depth = (s.saves || s.messages) ? 160 : 80;
            if (j != anchor && mine[j] >= depth) continue;
            float w = (1 + 1.8f * (j == anchor) + .9f * bool(s.saves) + 1.5f * bool(s.messages)
                     + .5f * (s.longest >= 12) + .16f * min(s.views, 5)) / sqrtf(1 + s.last / (8.f * HOUR));
            float rarity = 1.f / sqrtf(h.visitors(j) + 3);
            // У самых популярных объявлений берём только часть посетителей.
            int step = 1 + h.visitors(j) / 1800;
            for (int i = h.start[j]; i < h.start[j + 1]; i += step) {
                const auto& v = h.audience[i];
                if (v.user == user) continue;
                auto& p = peer[v.user];
                if (!p.shared) {
                    neighbors.push_back(v.user);
                    p.latest = v.age;
                }
                float strength = w * v.intent / sqrtf(1 + v.age / (3.f * DAY));
                ++p.shared;
                p.overlap += abs(v.age - s.last) < HOUR;
                p.weight += strength;
                p.rare += strength * rarity;
                p.sync += strength / (1 + abs(v.age - s.last) / (2.f * HOUR));
                if (j == anchor) p.anchor_time = v.age;
                if (j < h.n && h.category[j] != category) p.outside += strength;
                if (s.saves || s.messages) p.intent += strength;
            }
        }
        List ranked;
        for (int u : neighbors) {
            const auto& p = peer[u];
            ranked.emplace_back((p.rare + .07f * p.weight) * sqrtf(p.shared / (h.length(u) + 8.f)), u);
        }
        best(ranked, 300);
        return ranked;
    }

    Vote& offer(int j) {
        if (slot[j] < 0) {
            slot[j] = votes.size();
            votes.push_back(Vote{j});
        }
        return votes[slot[j]];
    }

    void collect(int u) {
        const auto& p = peer[u];
        float norm = 1 / sqrtf(h.length(u) + 3.f);
        int next_shared = NEVER;
        int begin = max(h.offset[u], h.stop[u] - 160);
        for (int i = h.stop[u] - 1; i >= begin; --i) {
            int j = h.item[i], t = h.age(i);
            if (t > 14 * DAY) break;
            // Идём от новых событий к старым, поэтому уже знаем время следующего совпадения.
            if (mine[j] >= 0) {
                next_shared = t;
                continue;
            }
            if (j >= h.n || h.category[j] != category) continue;
            auto& v = offer(j);
            int a = h.action[i], gap = abs(p.latest - t);
            float strength = norm * (a == MESSAGE ? 4.f : a == SAVE ? 2.f : 1.f) / (1 + t / float(2 * DAY));
            float w = p.weight * strength;
            if (v.last_user != u) {
                v.last_user = u;
                ++v.count;
                v.repeated += p.shared >= 2;
                v.similar_time += p.overlap > 0;
                v.max_shared = max(v.max_shared, p.shared);
                v.shared += p.weight;
            }
            v.closest = min(v.closest, gap);
            v.messages += a == MESSAGE;
            v.saves += a == SAVE;
            v.early += t <= DAY;
            v.mass += w;
            v.peak = max(v.peak, w);
            v.rare += p.rare * strength;
            v.intent += p.intent * strength;
            v.sync += p.sync * strength;
            v.others += p.outside * strength;
            if (a == MESSAGE) v.paid += w;
            if (p.anchor_time < NEVER) v.anchor += w / sqrtf(1 + abs(t - p.anchor_time) / 120.f);
            if (next_shared != NEVER) v.before += w / (1 + (t - next_shared) / 600.f);
            if (t < p.latest) v.after += w / (1 + gap / 600.f);
            v.nearby += w / sqrtf(1 + gap / 120.f);
        }
    }

    void add_local_candidates() {
        List places, cold;
        for (int city = 0; city < h.places; ++city) {
            if (!region[city].position) continue;
            float affinity = region[city].weight / (buyer.weight + .01f)
                           + local[city].weight / (group.weight + .01f) + (h.city[anchor] == city);
            places.emplace_back(affinity, city);
            const auto& market = h.local[category * h.places + city];
            if (!market.cold.empty()) cold.emplace_back(affinity / (market.cold.size() + 10), city);
        }
        best(places, 4);
        for (auto place : places) {
            const auto& market = h.local[category * h.places + place.second];
            for (auto item : market.popular) offer(item.second);
        }
        // Без истории в одной локации карточки не различить. Берём первые по ID.
        best(cold, 4);
        for (auto place : cold) {
            const auto& ids = h.local[category * h.places + place.second].cold;
            for (int k = 0; k < min(12, int(ids.size())); ++k) offer(ids[k]);
        }
    }

    List candidates(int limit) {
        const auto& market = h.groups[category];
        for (int j : seen) {
            if (j < h.n && h.category[j] == category) offer(j);
        }
        for (auto neighbor : similar_users()) collect(neighbor.second);
        for (auto item : market.popular) offer(item.second);
        add_local_candidates();

        // Позже отфильтруем опору и объявления, по которым уже писали.
        int needed = limit + 1 + group.messages;
        for (int j : market.all) {
            if (int(votes.size()) >= needed) break;
            offer(j);
        }
        return shortlist(limit);
    }

    List shortlist(int limit) const {
        List warm, fresh;
        for (int k = 0; k < int(votes.size()); ++k) {
            const auto& v = votes[k];
            int j = v.item, city = h.city[j];
            if (j == anchor || (mine[j] >= 0 && past[mine[j]].messages)) continue;
            const auto& p = h.stats[j];
            float geo = 1 + .6f * (city == h.city[anchor]) + local[city].weight / (group.weight + .01f)
                        + region[city].weight / (buyer.weight + .01f);
            if (!p.first) {
                fresh.emplace_back(geo / (10 + h.local[h.market(j)].cold.size()), k);
                continue;
            }
            float affinity = (v.mass + v.anchor + v.nearby + 2 * v.rare + v.after) / sqrtf(h.visitors(j) + 4);
            float priority = geo * (p.quality * affinity + .02f * p.hot);
            if (mine[j] >= 0) {
                const auto& m = past[mine[j]];
                priority += 10 / (1 + m.last / float(DAY)) + 15 * bool(m.saves);
            }
            warm.emplace_back(priority, k);
        }
        // Оставляем до 20 мест для карточек без истории.
        best(warm, limit - min(20, int(fresh.size())));
        best(fresh, limit - int(warm.size()));
        warm.insert(warm.end(), fresh.begin(), fresh.end());
        return warm;
    }

    void reset() {
        // Не обнуляем массивы на весь регион после каждого запроса.
        for (int j : seen) mine[j] = -1;
        for (int u : neighbors) peer[u] = Peer{};
        for (auto& v : votes) slot[v.item] = -1;
        seen.clear();
        neighbors.clear();
        past.clear();
        votes.clear();
        buyer = group = Interest{};
        std::fill(local.begin(), local.end(), Interest{});
        std::fill(region.begin(), region.end(), Interest{});
    }

    void features(const Vote& v, float score, int rank, float* x) const;
};

#include "columns.hpp"

void Search::features(const Vote& v, float score, int rank, float* x) const {
    int j = v.item, location = h.city[j], n = h.visitors(j);
    const auto& p = h.stats[j];
    const auto& a = h.stats[anchor];
    const auto& market = h.local[h.market(j)];
    const auto& city = local[location];
    const auto& area = region[location];
    const auto m = mine[j] < 0 ? Interest{} : past[mine[j]];
    const auto base = mine[anchor] < 0 ? Interest{} : past[mine[anchor]];

    // Позиция до ранжирования и статистика объявления.
    x[F::rank] = rank;
    x[F::proposal] = score;
    x[F::inventory] = h.groups[category].all.size();
    x[F::supply] = market.cold.size();
    x[F::fresh] = market.fresh;
    x[F::cold] = n == 0;
    x[F::age] = p.first;
    x[F::last] = p.last;
    x[F::last_msg] = p.last_msg;
    x[F::visitors] = n;
    x[F::week] = p.week;
    x[F::day] = p.day;
    x[F::six] = p.six;
    x[F::hour] = p.hour;
    x[F::messages] = p.messages;
    x[F::today] = p.today;
    x[F::saves] = p.saves;
    x[F::returns] = p.returns;
    x[F::engagement] = p.dwell / (n + 4.f);
    x[F::skip] = p.short_view / (n + 4.f);
    x[F::demand] = p.traffic;
    x[F::quality] = p.quality;
    x[F::trend] = p.hot;
    x[F::conversion] = (p.messages + .4f) / (n + 10);
    x[F::lift] = (p.messages + .2f) / (p.bias + .5f);
    x[F::bias] = p.bias / (n + 1);

    // Интерес покупателя к локации и связь с опорой.
    x[F::same_location] = location == h.city[anchor];
    x[F::local_views] = city.views;
    x[F::local_messages] = city.messages;
    x[F::local_saves] = city.saves;
    x[F::local_share] = city.weight / (group.weight + .01f);
    x[F::local_latest] = city.last;
    x[F::area_share] = area.weight / (buyer.weight + .01f);
    x[F::area_latest] = area.last;
    x[F::area_contacts] = area.messages;
    x[F::area_recent] = area.recent;
    x[F::anchor_age] = a.first;
    x[F::anchor_visitors] = h.visitors(anchor);
    x[F::anchor_last] = base.last;
    x[F::anchor_saved] = base.saves;
    x[F::anchor_messages] = base.messages;
    x[F::age_gap] = std::abs(std::log1p(p.first / 3600.f) - std::log1p(a.first / 3600.f));
    x[F::buyer_items] = seen.size();
    x[F::buyer_views] = group.views;
    x[F::buyer_messages] = group.messages;
    x[F::buyer_saves] = group.saves;
    x[F::buyer_recent] = group.recent;
    x[F::buyer_last] = group.last;
    x[F::buyer_total] = buyer.views;
    x[F::buyer_contacts] = buyer.messages;
    x[F::buyer_dwell] = group.dwell;
    x[F::ratio] = group.weight / (buyer.weight + .01f);

    // Личные действия по кандидату.
    x[F::seen] = m.position > 0;
    x[F::my_last] = m.last;
    x[F::my_views] = m.views;
    x[F::my_first] = m.first;
    x[F::my_saves] = m.saves;
    x[F::my_saved] = m.saved;
    x[F::my_recent] = m.recent;
    x[F::my_returns] = m.returns;
    x[F::my_dwell] = m.dwell;
    x[F::my_longest] = m.longest;
    x[F::my_position] = m.position;
    x[F::my_share] = m.weight / (group.weight + .01f);
    x[F::my_gap] = m.last - base.last;
    x[F::my_duration] = m.first - m.last;

    // Сколько соседей видели объявление и когда.
    x[F::peers] = v.count;
    x[F::peer_multi] = v.repeated;
    x[F::peer_messages] = v.messages;
    x[F::peer_saves] = v.saves;
    x[F::peer_gap] = v.closest;
    x[F::peer_max] = v.max_shared;
    x[F::peer_sync] = v.similar_time;
    x[F::peer_day] = v.early;
    x[F::mass] = v.mass;
    x[F::peak] = v.peak;
    x[F::rare] = v.rare;
    x[F::cross_category] = v.others;
    x[F::contact] = v.paid;
    x[F::shared] = v.shared;
    x[F::nearby] = v.nearby;
    x[F::anchor_support] = v.anchor;
    x[F::after] = v.after;
    x[F::before] = v.before;
    x[F::intent] = v.intent;
    x[F::sync] = v.sync;
    x[F::fraction] = v.count / (n + 3.f);
    x[F::mass_share] = v.mass / (n + 3.f);
    x[F::lift_peers] = v.count / sqrtf(n + 5);
    x[F::mix] = v.others / (v.mass + .05f);
    x[F::synchrony] = v.sync / (v.mass + .05f);
    x[F::density] = v.rare / (v.mass + .05f);
    x[F::support] = v.nearby / (v.mass + .05f);
}

// Индекс общий, у каждого потока свой буфер для поиска.
struct Engine {
    History history;
    vector<Search> workers;

    Engine(History&& input, int threads) : history(std::move(input)) {
        for (int i = 0; i < threads; ++i) workers.emplace_back(history);
    }
};

extern "C" Engine* build(int n, int total, int cats, int places, int users, int cutoff, int threads,
                         const int* category, const int* city, const int* bounds,
                         const int* ids, const int* ts, const int* kinds) {
    return new Engine(History(n, total, cats, places, users, cutoff, category, city, bounds, ids, ts, kinds), threads);
}

extern "C" void release(Engine* engine) { delete engine; }

extern "C" void generate(Engine* engine, int count, const int* users, const int* anchors,
                         int limit, int* sizes, int* rows, float* features) {
    int threads = engine->workers.size();
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int q = 0; q < count; ++q) {
        auto& search = engine->workers[omp_get_thread_num()];
        search.user = users[q];
        search.anchor = anchors[q];
        search.category = engine->history.category[search.anchor];
        search.profile();
        List selected = search.candidates(limit);
        sizes[q] = selected.size();
        for (int k = 0; k < sizes[q]; ++k) {
            const Vote& v = search.votes[selected[k].second];
            int index = q * limit + k;
            rows[index] = v.item;
            search.features(v, selected[k].first, k + 1, features + index * F::N);
        }
        search.reset();
    }
}

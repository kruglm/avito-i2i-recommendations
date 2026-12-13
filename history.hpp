#pragma once
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

constexpr int HOUR = 3600, DAY = 24 * HOUR, NEVER = 30 * DAY;
constexpr int VIEW = 1, SAVE = 2, MESSAGE = 3;
using std::vector;
using std::min;
using std::max;
using List = vector<std::pair<float, int>>;

// При равных баллах сортируем по индексу, чтобы порядок был воспроизводимым.
inline void best(List& values, int n) {
    auto better = [](auto a, auto b) {
        return a.first == b.first ? a.second < b.second : a.first > b.first;
    };
    if (int(values.size()) > n) {
        std::nth_element(values.begin(), values.begin() + n, values.end(), better);
        values.resize(n);
    }
    std::sort(values.begin(), values.end(), better);
}

struct Interest {
    int views = 0, saves = 0, messages = 0, recent = 0, returns = 0;
    int last = NEVER, first = 0, saved = NEVER, dwell = 0, longest = 0, position = 0;
    float weight = 0;

    // t измеряется в секундах до среза. Чем меньше t, тем свежее событие.
    void add(int t, int action, int pause, int rank) {
        if (!position) position = rank;
        returns += t - last > HOUR;
        last = min(t, last);
        first = max(t, first);
        views += action == VIEW;
        saves += action == SAVE;
        messages += action == MESSAGE;
        if (action == SAVE) saved = min(saved, t);
        recent += t <= 6 * HOUR;
        if (action == VIEW) {
            dwell += min(180, pause);
            longest = max(longest, min(180, pause));
        }
        weight += (action == MESSAGE ? 8.f : action == SAVE ? 3.f : 1.f) / (1 + t / float(DAY));
    }
};

struct Item {
    int first = 0, last = NEVER, last_msg = NEVER, week = 0, day = 0, six = 0, hour = 0;
    int messages = 0, today = 0, saves = 0, returns = 0, dwell = 0, short_view = 0;
    float traffic = 0, bias = 0, quality = 0, hot = 0;

    void add(int t, int action, int gap) {
        first = max(first, t);
        last = min(last, t);
        if (action == VIEW) {
            week += t <= 7 * DAY;
            day += t <= DAY;
            six += t <= 6 * HOUR;
            hour += t <= HOUR;
            dwell += gap >= 12 && gap < 300;
            short_view += gap < 3;
        }
        if (action == MESSAGE) {
            messages += t <= 7 * DAY;
            today += t <= DAY;
            last_msg = min(last_msg, t);
        }
        saves += action == SAVE && t <= 7 * DAY;
        traffic += (action == MESSAGE ? 6.f : action == SAVE ? 3.f : 1.f) / (1 + t / float(3 * HOUR));
    }

    void score(int visitors) {
        float conversion = (messages + .15f * saves + .6f) / (visitors + 20);
        float speed = (.5f + today + .1f * six + .12f * hour) / (day + 10);
        quality = sqrtf(conversion * speed / (1 + last / float(DAY)));
        hot = quality * sqrtf((six + 1.f) * (traffic + 1) / (visitors + 4));
    }
};

struct Visitor {
    int user, age;
    float intent;
};

struct Market {
    List popular;
    vector<int> all, cold;
    int fresh = 0;
};

// Индекс одного региона. В аудитории учитываем и снятые объявления.
struct History {
    int n, places, users, cutoff;
    const int *category, *city, *offset, *item, *time, *action;
    vector<int> stop, start;
    vector<Visitor> audience;
    vector<Item> stats;
    vector<Market> groups, local;

    int age(int i) const { return cutoff - time[i]; }
    int visitors(int j) const { return start[j + 1] - start[j]; }
    int market(int j) const { return category[j] * places + city[j]; }
    int length(int u) const { return stop[u] - offset[u]; }
    int pause(int u, int i) const { return i + 1 < stop[u] ? time[i + 1] - time[i] : NEVER; }

    History(int count, int total, int cats, int locations, int buyers, int cut,
            const int* cat, const int* loc, const int* bounds, const int* ids,
            const int* ts, const int* kinds)
        : n(count), places(locations), users(buyers), cutoff(cut), category(cat), city(loc),
          offset(bounds), item(ids), time(ts), action(kinds), stop(users), start(total + 1),
          stats(n), groups(cats), local(cats * places) {
        // Сначала считаем уникальных посетителей, чтобы выделить память под весь индекс сразу.
        vector<int> cursor(total, -1);
        for (int u = 0; u < users; ++u) {
            stop[u] = std::lower_bound(time + offset[u], time + offset[u + 1], cutoff) - time;
            for (int i = offset[u]; i < stop[u]; ++i) {
                int j = item[i];
                if (cursor[j] != u) {
                    cursor[j] = u;
                    ++start[j + 1];
                }
            }
        }
        for (int j = 0; j < total; ++j) {
            cursor[j] = start[j];
            start[j + 1] += start[j];
        }
        // Посетители объявления j занимают отрезок от start[j] до start[j + 1].
        audience.resize(start.back());
        for (int u = 0; u < users; ++u) {
            int sent = 0;
            for (int i = offset[u]; i < stop[u]; ++i) sent += action[i] == MESSAGE;
            for (int i = offset[u]; i < stop[u]; ++i) {
                int j = item[i], t = age(i), a = action[i], gap = pause(u, i);
                int& end = cursor[j];
                bool first = end == start[j] || audience[end - 1].user != u;
                if (first) audience[end++] = {u, t, 1};
                auto& v = audience[end - 1];
                v.age = t;
                v.intent = max(v.intent, a == MESSAGE ? 2.4f : a == SAVE ? 1.7f :
                               gap >= 12 && gap < 300 ? 1.25f : 1.f);
                if (j < n) {
                    auto& p = stats[j];
                    p.add(t, a, gap);
                    if (first) p.bias += (sent + .5f) / (length(u) + 10);
                    else p.returns += a == VIEW;
                }
            }
        }
        for (int j = 0; j < n; ++j) {
            auto& group = groups[category[j]];
            auto& city = local[market(j)];
            auto& p = stats[j];
            group.all.push_back(j);
            if (!visitors(j)) {
                city.cold.push_back(j);
            } else {
                p.score(visitors(j));
                group.popular.emplace_back(p.hot, j);
                city.popular.emplace_back(p.hot, j);
                city.fresh += p.first <= 3 * DAY;
            }
        }
        for (auto& group : groups) best(group.popular, 480);
        for (auto& city : local) best(city.popular, 180);
    }
};

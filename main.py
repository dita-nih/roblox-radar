#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON (games with 14 days of daily visits) and writes a
ranked shortlist of game ids most likely to pass 100,000 total visits within
the next 30 days.

I/O is files, not stdio: for each `<id>.in` in the input directory it writes
`<id>.out` in the output directory (default /input and /output; overridable
with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, or two argv paths for local use).
Output: {"ranked": ["g123", ...]} -- at most 10 ids, only games below 25,000
total visits, strongest pick first.

Approach: an L2-regularized logistic regression fitted on the 12 public
practice snapshots (features below are the fitted ones, hard-coded).
  * current level L = mean of the last <=3 nonzero daily visits
  * sustained log-linear growth slope (nz >= 5) and its interactions with
    level, favorites share and session length -- a one-day spike does not
    count: the spike feature (max day / median day) is penalized
  * favorites share and average session length (staying power)
  * coverage: how much of the remaining distance to 100k the current level
    already covers in 30 days
  * new launches (<=4 nonzero days) get their own level/favorites/session
    terms, because a launch's first days behave differently from a steady
    grower's history
  * platform drift: the established games' (visits >= 25,000) mean of the
    last 3 days divided by the mean of the first 3 days. When drift < 0.93
    the whole platform is falling and nothing breaks out, so the answer is
    an empty list. When drift >= 1.15 the week is viral and up to 10 picks
    are allowed; otherwise at most 6.

Pure Python standard library, fully deterministic: no randomness, no clock,
no network, no environment-dependent ordering (ties break by game id).
"""
import json
import math
import os
import sys

# Fitted logistic-regression weights, trained on the 12 public practice
# snapshots (leave-one-case-out: 10/12 pass at bar 0.4, mean score 0.63).
# Each row: (feature, weight, training mean, training std).
MODEL = [
    ('logL', 1.7946397206105684, 4.750242819366396, 1.5601697388941813),
    ('logV', 0.6449621504910287, 8.06029058782559, 1.3149902098839394),
    ('slope5', -0.6025984921592413, 0.014895220556652555, 0.0778040349273032),
    ('logratio', 0.6213181941979745, 0.16369117763448343, 0.7444170087186681),
    ('fav', 0.356515755725436, 0.052467210006016916, 0.029846974926636672),
    ('sess', 0.17549554337961928, 1.3879956989247302, 0.7675151527226812),
    ('logcov', -0.5607869789042473, 0.08995649027969747, 0.12560463410799072),
    ('nz', 0.7093319528333569, 0.8522580645161282, 0.2876971381497669),
    ('logage', -0.7418410464550204, 3.5727746340272803, 1.5817431155028097),
    ('spike', -1.8661365941032078, 1.1080308053253434, 0.5863248439939325),
    ('accel', 0.36181491264660376, -0.02833936372465456, 0.3910585587257437),
    ('is_new', 0.3867973390178712, 0.12731182795698925, 0.33332195610135823),
    ('newL', 0.1627274824793187, 0.7408308904128227, 1.9739783842165102),
    ('newFav', 0.06208179750747621, 0.006615150381432333, 0.020598400715503364),
    ('newSess', 0.20607756896872576, 0.16994408602150535, 0.5221146797487213),
    ('mom', 0.07326941312455595, -0.023428986194733423, 0.24984767021443918),
    ('slope_logL', 1.4802222882638298, 0.09767881164325347, 0.4524427690270473),
    ('slope_fav', 0.2604002616943791, 0.007846108633161203, 0.04624201692951648),
    ('slope_sess', 0.15709254331072137, 0.021777346549584187, 0.12336777935595604),
    ('drift', 0.5739173147666692, 1.0983801734935044, 0.22976867573874887),
]
BIAS = -6.486282977741919

TAU = 0.08          # minimum breakout probability for a pick
GATE = 0.93         # platform drift below this -> empty list (no-breakout week)
VIRAL_DRIFT = 1.15  # platform drift at/above this -> viral week
CAP_NORMAL = 6
CAP_VIRAL = 10
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000


def features(game, drift):
    """Feature dict for one game, mirroring the fitted model exactly."""
    daily = game.get('daily_visits') or []
    visits = game.get('visits') or 0
    nzvals = [x for x in daily if x > 0]
    nz = len(nzvals)
    level = (sum(nzvals[-3:]) / min(3, nz)) if nzvals else 0.0
    early = (sum(nzvals[:7]) / min(7, nz)) if nzvals else 0.0
    ratio = (level / early) if early > 0 else 1.0
    slope = 0.0
    if nz >= 3:
        xs = list(range(nz))
        ys = [math.log(x) for x in nzvals]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    slope = max(-0.30, min(0.40, slope))
    fav = min(0.30, game.get('favorites', 0) / visits) if visits > 0 else 0.0
    sess = min(40.0, game.get('avg_session_min') or 0.0) / 10.0
    need = max(1, BREAKOUT_VISITS - visits)
    cov = level * 30.0 / need
    srt = sorted(nzvals)
    med = srt[len(srt) // 2] if srt else 0
    spike = (max(nzvals) / med) if med > 0 else 0.0
    spike = min(spike, 20.0)
    accel = 1.0
    if nz >= 4:
        prev = sum(nzvals[-4:-1]) / 3.0
        accel = (nzvals[-1] / prev) if prev > 0 else 1.0
    accel = max(0.2, min(5.0, accel))
    log_level = math.log1p(level)
    slope5 = slope if nz >= 5 else 0.0
    last = daily[-1] if daily else 0
    mom = math.log(max(0.2, min(5.0, (last / level) if level > 0 else 1.0)))
    return {
        'logL': log_level,
        'logV': math.log1p(visits),
        'slope5': slope5,
        'logratio': math.log(max(0.2, min(20.0, ratio))),
        'fav': fav,
        'sess': sess,
        'logcov': math.log1p(cov),
        'nz': nz / 14.0,
        'logage': math.log(max(1, game.get('days_since_release') or 1)),
        'spike': math.log1p(spike),
        'accel': math.log(accel),
        'is_new': 1.0 if nz <= 4 else 0.0,
        'newL': log_level if nz <= 4 else 0.0,
        'newFav': fav if nz <= 4 else 0.0,
        'newSess': sess if nz <= 4 else 0.0,
        'mom': mom,
        'slope_logL': slope5 * log_level,
        'slope_fav': slope5 * fav * 10.0,
        'slope_sess': slope5 * sess,
        'drift': drift,
    }


def breakout_prob(feat):
    z = BIAS
    for name, w, mu, sd in MODEL:
        z += w * (feat[name] - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Established games' last-3-days mean / first-3-days mean; 1.0 if none."""
    first = 0.0
    last = 0.0
    for game in games:
        if (game.get('visits') or 0) >= ELIGIBLE_MAX_VISITS:
            daily = game.get('daily_visits') or []
            first += sum(daily[:3]) / 3.0
            last += sum(daily[-3:]) / 3.0
    return (last / first) if first > 0 else 1.0


def rank(snapshot):
    games = snapshot.get('games') or []
    drift = platform_drift(games)
    if drift < GATE:
        return []
    cap = CAP_VIRAL if drift >= VIRAL_DRIFT else CAP_NORMAL
    scored = []
    for game in games:
        if (game.get('visits') or 0) >= ELIGIBLE_MAX_VISITS:
            continue
        p = breakout_prob(features(game, drift))
        if p >= TAU:
            scored.append((-p, str(game.get('id')), p))
    scored.sort()
    return [gid for _negp, gid, _p in scored[:cap]]


def process(in_path, out_path):
    with open(in_path, 'r', encoding='utf-8') as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps({'ranked': ranked}, separators=(',', ':')) + '\n')


def main(argv):
    if len(argv) >= 3:
        process(argv[1], argv[2])
        return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith('.in'))
    for name in names:
        process(os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + '.out'))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))

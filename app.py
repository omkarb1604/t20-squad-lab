import streamlit as st

from predictor import load_forest, load_players, predict, team_features

st.set_page_config(page_title="T20 Squad Lab", layout="wide")
profiles = load_players()
forest = st.cache_resource(load_forest)()
st.title("T20 Squad Lab")
st.write("Build a synthetic XI from 2023 Tier 1 profiles. Compare a replacement at the same workload.")
lineup = []
valid = True
for role, title, count, weights, unit in [
    ("bat", "Batting allocation", 6, [26, 24, 22, 20, 16, 12], "balls"),
    ("bowl", "Bowling allocation", 5, [4] * 5, "overs"),
]:
    pool = sorted(name for name, profile in profiles.items() if profile[0] == role)
    with st.expander(title, expanded=False):
        chosen = st.multiselect(f"Select {count} players", pool, default=pool[:count], key=role)
        columns = st.columns(3)
        for slot, name in enumerate(chosen):
            weight = columns[slot % 3].number_input(
                f"{name} · {unit}", 0, 120 if role == "bat" else 4,
                weights[min(slot, count - 1)], key=f"{role}-{name}")
            lineup.append((name, weight))
        total = sum(w for name, w in lineup if profiles[name][0] == role)
        target = 120 if role == "bat" else 20
        st.caption(f"{total} / {target} {unit} allocated")
        if len(chosen) != count or total != target:
            st.warning(f"Select {count} players and allocate {target} {unit}.")
            valid = False
if not valid:
    st.stop()

left, right = st.columns(2)
names = [name for name, _ in lineup]
out = left.selectbox("Player out", names)
candidates = [n for n in profiles if n not in names and profiles[n][0] == profiles[out][0]]
incoming = right.selectbox("Player in", sorted(candidates))
alternative = [(incoming if n == out else n, w) for n, w in lineup]
before, after = [team_features(team, profiles) for team in (lineup, alternative)]
base, swap = [predict(f, forest) for f in (before, after)]
a, b, c = st.columns(3)
a.metric("Baseline season win rate", f"{base:.1%}")
b.metric("After swap", f"{swap:.1%}", f"{100 * (swap - base):+.1f} pp")
c.metric("Change over 14 matches", f"{14 * (swap - base):+.2f} wins")
st.subheader("What changed in the XI?")
labels = [f"{role} · {metric}" for role in ("Batting", "Bowling")
          for metric in ("balls per boundary", "balls per wicket", "dot-ball share")]
st.table([{"Team feature": label, "Baseline": x, "After swap": y}
          for label, x, y in zip(labels, before, after)])
st.caption("Estimates use historical team-season relationships. Venue, opposition and batting order are outside the model.")

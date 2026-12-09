"""Streamlit dashboard. Run: streamlit run dashboard.py --server.address 127.0.0.1"""
import pandas as pd
import streamlit as st

from fraudshield import db

st.set_page_config(page_title="FraudShield AI", layout="wide")
st.title("FraudShield AI")
st.caption("Simulated events on synthetic data. Not validated for financial decisions.")

if st.button("Refresh"):
    st.rerun()

s = db.stats()
c1, c2 = st.columns(2)
c1.metric("Events scored", s["total"])
c2.metric("Events flagged", s["flagged"])

events = pd.DataFrame(db.recent_events(limit=200))
if events.empty:
    st.info("No events yet. Start the API, then run `python simulate.py`.")
else:
    st.subheader("Score over recent events")
    st.line_chart(events.sort_values("id").set_index("id")["score"])
    st.subheader("Flagged events")
    flagged = events[events["flagged"] == 1][["id", "created_at", "amount", "score", "reasons"]]
    st.dataframe(flagged, use_container_width=True, hide_index=True)

from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from analytics import prepare, anomalies, evaluate, estimate_rul
from generate_data import generate

st.set_page_config(page_title='BatteryIQ',layout='wide')
st.title('BatteryIQ | Battery Health Analytics')
st.caption('Research prototype • exploratory cell-cycle analytics • not a validated battery safety system')
upload=st.sidebar.file_uploader('Upload compatible CSV',type='csv')
threshold=st.sidebar.slider('Illustrative end-of-life SoH (%)',70,90,80)
@st.cache_data
def run(raw):
    d=anomalies(prepare(raw)); return d
try:
    raw=pd.read_csv(upload) if upload else generate()
    d=run(raw)
except (ValueError,TypeError) as e:
    st.error(str(e)); st.stop()
st.info('Synthetic demonstration data' if not upload else 'User-uploaded data; provenance and units must be checked.')
latest=d.groupby('cell_id').tail(1)
a,b,c,e=st.columns(4)
a.metric('Cells',d.cell_id.nunique()); b.metric('Valid rows',len(d)); c.metric('Mean latest SoH',f'{latest.soh_pct.mean():.1f}%'); e.metric('Exploratory flags',int(d.anomaly.sum()))
st.caption(f'Rows removed in validation: {len(raw)-len(d)}')
cell=st.sidebar.selectbox('Cell',sorted(d.cell_id.unique()))
g=d[d.cell_id==cell]
t1,t2,t3,t4=st.tabs(['Degradation','Anomalies','Model evaluation','Lifetime estimate'])
with t1:
    st.plotly_chart(px.line(d,x='cycle',y='soh_pct',color='cell_id',labels={'soh_pct':'Capacity-based SoH (%)'}),use_container_width=True)
    st.plotly_chart(px.line(g,x='cycle',y='resistance_mohm',title='Resistance trend'),use_container_width=True)
with t2:
    st.plotly_chart(px.scatter(g,x='cycle',y='temperature_c',color='anomaly',title='Temperature and multivariate anomaly flags'),use_container_width=True)
    st.dataframe(g[g.anomaly]); st.caption('Flags do not establish faults or safety hazards. Age-related drift can also trigger flags.')
with t3:
    try:
        pred,m=evaluate(d)
        st.write(m)
        st.plotly_chart(px.scatter(pred,x='soh_pct',y='predicted_soh',color='cell_id',title='Held-out cells: measured vs estimated SoH'),use_container_width=True)
        st.caption('Cell-group holdout prevents cell overlap. This estimates contemporaneous SoH, not future lifetime.')
    except ValueError as ex: st.warning(str(ex))
with t4:
    st.dataframe(estimate_rul(d,threshold)); st.caption('Recent linear trend extrapolation; uncertainty is not quantified and estimates are not validated.')
st.download_button('Download processed results',d.to_csv(index=False),'battery_analysis.csv','text/csv')

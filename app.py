from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ExoVision AI', page_icon='🪐', layout='wide')
st.markdown('''<style>.stApp {background-color:#0b1220;color:#e2e8f0;} [data-testid="stSidebar"] {background-color:#111d30;} [data-testid="stMetric"] {background:#152238;padding:16px;border-radius:12px;} </style>''', unsafe_allow_html=True)
@st.cache_data
def configuration():
    return json.loads((ROOT/'models/hybrid_config.json').read_text())
@st.cache_resource
def xgb():
    return joblib.load(ROOT/'models/ExoVision_XGB.joblib')
@st.cache_resource
def cnn():
    import tensorflow as tf
    return tf.keras.models.load_model(ROOT/'models/ExoVision_Dual_CNN.keras', compile=False)
@st.cache_data
def demos():
    df=pd.read_csv(ROOT/'data/demo_candidates.csv')
    with np.load(ROOT/'data/demo_lightcurves.npz',allow_pickle=False) as f:
        arrays={k:f[k] for k in f.files}
    assert np.array_equal(df.kepid.to_numpy(),arrays['kepid'])
    assert np.array_equal(df.kepoi_name.astype(str).str.strip().to_numpy(),np.char.strip(arrays['koi_name'].astype(str)))
    assert np.array_equal(df.actual_label.to_numpy(),arrays['y'])
    return df,arrays
C=configuration(); F=C['features']; W=C['xgb_weight']; T=C['hybrid_threshold']
NAMES=['Orbital period (days)','Transit duration (hours)','Transit depth (ppm)','Model SNR','Impact parameter','Stellar temperature (K)','Stellar radius (solar radii)','Stellar log g (cgs)']
def numeric(df):
    return df[F].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
def label(p,t): return 'Planet-like' if p>=t else 'False positive'
def result(p,t):
    st.metric('Planet-like score',f'{p:.4f}')
    st.progress(float(np.clip(p,0,1)))
    st.write(f'**Classification: {label(p,t)}** | Threshold: {t:.3f}')
    st.caption('Model score, not a calibrated probability or planetary confirmation.')
def picture(path):
    if path.exists(): st.image(str(path),use_container_width=True)
    else: st.warning(f'Missing asset: {path.name}')
def curve(arr,title):
    fig=go.Figure(go.Scatter(x=np.arange(len(arr)),y=arr[:,0],mode='lines',name='Normalized flux'))
    missing=arr[:,1]==0
    fig.add_scatter(x=np.where(missing)[0],y=arr[missing,0],mode='markers',name='Interpolated bin')
    fig.update_layout(title=title,xaxis_title='Bin index',yaxis_title='Normalized flux',template='plotly_dark',height=330)
    st.plotly_chart(fig,use_container_width=True)
st.sidebar.title('🪐 ExoVision AI')
page=st.sidebar.radio('Navigation',['Mission Control','Candidate Prediction','Hybrid Analysis','Batch Prediction','Explainable AI','Model Performance','About the Mission'])
st.sidebar.caption('Research prototype · Kepler candidate vetting')
st.title('🪐 ExoVision AI')
st.caption('Astronomical candidate classification | XGBoost + dual-input CNN')
if page=='Mission Control':
    st.header('Mission Control')
    a,b,c=st.columns(3); a.metric('Test accuracy','84.03%'); b.metric('F1-score','0.8455'); c.metric('ROC-AUC','0.9133')
    st.write('Combining eight catalog features with global and local phase-folded stellar light curves.')
    st.write(f'**Fusion:** {W:.0%} XGBoost + {1-W:.0%} CNN · Threshold {T:.3f}')
    st.info('The hybrid improved test F1 by 1.63 percentage points, but its 95% confidence interval includes zero.')
    st.write('597 processed candidates · 119 test candidates · 2,000 bootstrap resamples')
elif page=='Candidate Prediction':
    st.header('Catalog-only prediction')
    df,_=demos(); defaults=numeric(df).median().fillna(0)
    st.caption('Manual inputs use XGBoost only. Defaults are demonstration medians, not a real candidate.')
    with st.form('manual'):
        cols=st.columns(2); values={}
        for i,(f,n) in enumerate(zip(F,NAMES)):
            values[f]=cols[i%2].number_input(n,value=float(defaults[f]),format='%.6f')
        submit=st.form_submit_button('Classify candidate')
    if submit:
        if any(values[f]<=0 for f in ['koi_period','koi_duration','koi_steff','koi_srad']) or values['koi_duration']>=24*values['koi_period'] or any(values[f]<0 for f in ['koi_depth','koi_model_snr','koi_impact']):
            st.error('Check physical input ranges: positive period, duration, temperature and radius; nonnegative depth, SNR and impact; duration shorter than period.')
        else:
            p=float(xgb().predict_proba(numeric(pd.DataFrame([values])))[0,1]); result(p,C['xgb_threshold'])
elif page=='Hybrid Analysis':
    st.header('Hybrid candidate analysis')
    df,d=demos(); i=st.selectbox('Select a demonstration candidate',range(len(df)),format_func=lambda i:str(df.iloc[i].kepoi_name))
    row=df.iloc[[i]]; g=d['X_global'][i:i+1]; l=d['X_local'][i:i+1]
    st.dataframe(row[F],use_container_width=True)
    a,b=st.columns(2)
    with a: curve(g[0],'Global orbital view')
    with b: curve(l[0],'Local transit view')
    if st.button('Run hybrid inference'):
        p=float(xgb().predict_proba(numeric(row))[0,1]); q=float(cnn().predict([g,l],verbose=0).ravel()[0]); h=W*p+(1-W)*q
        a,b,c=st.columns(3); a.metric('XGBoost',f'{p:.4f}'); b.metric('CNN',f'{q:.4f}'); c.metric('Hybrid',f'{h:.4f}')
        result(h,T); st.write(f'Weighted contributions: {W*p:.4f} + {(1-W)*q:.4f}')
        st.write('Catalog label:',label(int(row.actual_label.iloc[0]),0.5))
        out=row.copy(); out['xgb_score']=p; out['cnn_score']=q; out['hybrid_score']=h; out['prediction']=label(h,T)
        st.download_button('Download result',out.to_csv(index=False),'candidate_result.csv','text/csv')
    st.caption('Existing test examples, not new observations or independent validation.')
elif page=='Batch Prediction':
    st.header('Batch catalog prediction')
    st.caption('XGBoost only; missing numerical values are handled by the fitted imputer.')
    st.download_button('Download CSV template',pd.DataFrame(columns=F).to_csv(index=False),'template.csv','text/csv')
    upload=st.file_uploader('Upload CSV',type=['csv'])
    if upload:
        try:
            df=pd.read_csv(upload); missing=set(F)-set(df.columns)
            if missing: st.error('Missing columns: '+', '.join(sorted(missing)))
            elif df.empty: st.warning('CSV contains no candidates.')
            else:
                x=numeric(df); valid=x.notna().any(axis=1); out=df.copy(); out['planet_like_score']=np.nan; out['prediction']='Insufficient data'
                if valid.any():
                    p=xgb().predict_proba(x.loc[valid])[:,1]; out.loc[valid,'planet_like_score']=p; out.loc[valid,'prediction']=[label(v,C['xgb_threshold']) for v in p]
                st.dataframe(out,use_container_width=True); st.download_button('Download predictions',out.to_csv(index=False),'predictions.csv','text/csv')
        except Exception as e: st.error(f'Unable to process CSV: {e}')
elif page=='Explainable AI':
    st.header('Explainable AI'); base=ROOT/'assets/explainability'
    options={'SHAP importance':'shap_feature_importance.png','SHAP beeswarm':'shap_beeswarm.png','SHAP false-positive example':'shap_waterfall_class_0.png','SHAP planet-like example':'shap_waterfall_class_1.png','CNN false-positive saliency':'cnn_saliency_class_0.png','CNN planet-like saliency':'cnn_saliency_class_1.png','Hybrid contributions':'hybrid_contributions.png','Error analysis':'error_analysis.png'}
    choice=st.selectbox('Research visualization',list(options)); picture(base/options[choice]); st.caption('Saved research explanations from the test set, not live explanations of uploaded candidates. SHAP explains XGBoost raw output; saliency measures local flux sensitivity.')
elif page=='Model Performance':
    st.header('Model performance'); st.dataframe(pd.read_csv(ROOT/'results/final_model_comparison.csv',index_col=0),use_container_width=True)
    for f in ['final_model_comparison.png','final_confusion_matrices.png','final_roc_pr_curves.png']: picture(ROOT/'results'/f)
    st.subheader('Bootstrap uncertainty'); st.dataframe(pd.read_csv(ROOT/'assets/explainability/bootstrap_confidence_intervals.csv',index_col=0),use_container_width=True); picture(ROOT/'assets/explainability/confidence_intervals.png')
    st.warning('F1 improvement interval: −0.0324 to +0.0663. Superiority is not statistically established.')
else:
    st.header('About the Mission'); st.write('ExoVision AI uses NASA Kepler catalog features and MAST light curves. A dual-input 1D CNN learns global and local signal representations; weighted fusion combines its score with XGBoost.')
    st.markdown('[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) · [MAST](https://mast.stsci.edu/)')
    st.write('Positive labels include confirmed planets and unconfirmed candidates. The balanced pilot test set is small and may overlap earlier catalog experiments. Models have unequal training-set sizes. Scores are not calibrated probabilities. Raw FITS inference is not supported in this release.')

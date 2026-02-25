import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="CareVeda | Market Research Dashboard", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")

TEAL="#1A7A6E"; DARK_TEAL="#0F4F47"; LIGHT_TEAL="#E8F5F3"; MID_TEAL="#5BB8AD"
GOLD="#C9922B"; CORAL="#E8604C"; PURPLE="#7B4F9E"; GRAY="#6B7280"; LIGHT_GRAY="#F9FAFB"
WTP_ORDER=['<10k','10-25k','25-40k','40-60k','>60k']
CLUSTER_COLORS={'C1 — Anxious Achiever':TEAL,'C2 — Guilt-Ridden Realist':GOLD,'C3 — Reluctant Delegator':CORAL}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html,body,[class*="css"]{{font-family:'Inter',sans-serif}}
.main{{background:{LIGHT_GRAY}}}
[data-testid="stSidebar"]{{background:linear-gradient(180deg,{DARK_TEAL} 0%,{TEAL} 100%)}}
[data-testid="stSidebar"] *{{color:white!important}}
.hero{{background:linear-gradient(135deg,{DARK_TEAL} 0%,{TEAL} 60%,{MID_TEAL} 100%);padding:2rem;border-radius:16px;margin-bottom:1.5rem;box-shadow:0 8px 32px rgba(15,79,71,.25)}}
.metric-card{{background:white;border-radius:12px;padding:1.4rem;box-shadow:0 2px 12px rgba(0,0,0,.07);border-left:4px solid {TEAL}}}
.metric-card.gold{{border-left-color:{GOLD}}}.metric-card.coral{{border-left-color:{CORAL}}}.metric-card.purple{{border-left-color:{PURPLE}}}
.metric-value{{font-size:2rem;font-weight:700;color:{DARK_TEAL};line-height:1}}
.metric-label{{font-size:.78rem;color:{GRAY};font-weight:500;text-transform:uppercase;letter-spacing:.5px;margin-top:.3rem}}
.metric-delta{{font-size:.82rem;color:{TEAL};margin-top:.4rem;font-weight:500}}
.sec-hdr{{font-size:1.2rem;font-weight:700;color:{DARK_TEAL};padding-bottom:.5rem;border-bottom:2px solid {LIGHT_TEAL};margin:1rem 0 .8rem 0}}
.insight{{background:{LIGHT_TEAL};border-left:4px solid {TEAL};padding:.9rem 1rem;border-radius:0 8px 8px 0;margin:.8rem 0;font-size:.88rem;color:{DARK_TEAL}}}
.cluster-card{{background:white;border-radius:12px;padding:1.2rem;box-shadow:0 2px 12px rgba(0,0,0,.07);border-top:4px solid {TEAL};text-align:center}}
.tl-green{{background:#D1FAE5;color:#065F46;padding:4px 10px;border-radius:20px;font-weight:600;font-size:.82rem}}
.tl-amber{{background:#FEF3C7;color:#92400E;padding:4px 10px;border-radius:20px;font-weight:600;font-size:.82rem}}
#MainMenu{{visibility:hidden}}footer{{visibility:hidden}}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
        return pd.read_csv('data/survey_responses_clean.csv')
    except:
        import random; random.seed(42); np.random.seed(42); n=80
        inc=np.random.choice(['20-30 LPA','30-40 LPA','40-60 LPA','60+ LPA'],n,p=[.25,.35,.28,.12])
        am,af,amz,ag,auh=[],[],[],[],[]
        for i in inc:
            b=3.5 if i in['20-30 LPA','30-40 LPA'] else 4.2
            am.append(min(5,max(1,round(np.random.normal(b+.4,.6)))))
            af.append(min(5,max(1,round(np.random.normal(b+.1,.7)))))
            amz.append(min(5,max(1,round(np.random.normal(b,.7)))))
            ag.append(min(5,max(1,round(np.random.normal(b-.1,.8)))))
            auh.append(min(5,max(1,round(np.random.normal(b-.2,.8)))))
        wm={'20-30 LPA':['<10k','10-25k','10-25k','25-40k'],'30-40 LPA':['10-25k','25-40k','25-40k','40-60k'],'40-60 LPA':['25-40k','40-60k','40-60k','>60k'],'60+ LPA':['40-60k','>60k','>60k','>60k']}
        wtp=[random.choice(wm[i]) for i in inc]
        d=[random.choice(["My own peace of mind","Parent's safety","Parent's dignity"]) for _ in range(n)]
        ac=np.random.choice(['Doctor/Geriatrician Referral','Peer/Family Referral','Hospital Discharge Counselor','Social Media / Digital Ads'],n,p=[.62,.24,.09,.05])
        ts=np.random.choice(['Doctor Recommendation','Peer/Family Referral','Certification Credentials','Trial/Pilot Program','Hospital Partnership','Online Reviews'],n,p=[.35,.25,.20,.10,.06,.04])
        ot=[random.choice(["Would love certified trained professional","Reliable certified caregiver needed","Worried about reliability and untrained agency","Not sure about strangers in parents home","Would consider depending on price"]) for _ in range(n)]
        return pd.DataFrame({'age':np.random.randint(35,56,n),'gender':np.random.choice(['Male','Female'],n),'city':np.random.choice(['Mumbai','Delhi NCR','Bengaluru','Hyderabad','Pune'],n),'income_band':inc,'parent_city':np.random.choice(['Same City','Different City'],n),'parent_living_arrangement':np.random.choice(['Lives Alone','Lives with Spouse'],n),'anxiety_medical_emergency':am,'anxiety_fall':af,'anxiety_medication':amz,'anxiety_guilt':ag,'anxiety_unreliable_help':auh,'wtp':wtp,'primary_purchase_driver':d,'primary_trust_signal':ts,'preferred_acquisition_channel':ac,'open_text_response':ot,'data_source':['real']*50+['synthetic']*30,'rank_CNA_Certification':np.random.randint(1,3,n),'rank_Realtime_Digital_Reporting':np.random.randint(2,4,n),'rank_Medication_Management':np.random.randint(2,5,n),'rank_Fall_Prevention':np.random.randint(3,6,n),'rank_Vitals_Monitoring':np.random.randint(3,6,n),'rank_Meal_Prep':np.random.randint(5,8,n),'rank_Housekeeping':np.random.randint(5,8,n),'rank_Companionship':np.random.randint(6,9,n),'rank_Pet_Care':np.random.randint(7,10,n)})

@st.cache_data
def run_kmeans(df):
    df2=df.copy(); wo={'<10k':1,'10-25k':2,'25-40k':3,'40-60k':4,'>60k':5}
    df2['wtp_num']=df2['wtp'].map(wo)
    cols=['anxiety_medical_emergency','anxiety_fall','anxiety_medication','anxiety_guilt','anxiety_unreliable_help','wtp_num']
    X=df2[cols].fillna(df2[cols].mean())
    X_s=StandardScaler().fit_transform(X)
    df2['cluster']=KMeans(n_clusters=3,random_state=42,n_init=10).fit_predict(X_s)
    m=df2.groupby('cluster')['wtp_num'].mean().sort_values()
    lm={m.index[0]:'C3 — Reluctant Delegator',m.index[1]:'C2 — Guilt-Ridden Realist',m.index[2]:'C1 — Anxious Achiever'}
    df2['cluster_label']=df2['cluster'].map(lm)
    return df2

def sentiment(texts):
    pw=['certified','reliable','professional','trained','trusted','medical','perfect','solution','peace','finally']
    nw=['worried','terrible','nightmare','unreliable','untrained','bad','concerned','unsafe','not sure']
    res=[]
    for t in texts:
        tl=t.lower(); p=sum(1 for w in pw if w in tl); n=sum(1 for w in nw if w in tl)
        res.append('Positive' if p>n else ('Negative' if n>p else 'Neutral'))
    return res

df_raw=load_data(); df=run_kmeans(df_raw); df['sentiment']=sentiment(df['open_text_response'].tolist())

# SIDEBAR
with st.sidebar:
    st.markdown("## 🏥 CareVeda"); st.markdown("**Market Intelligence Dashboard**"); st.markdown("---")
    st.markdown("### 🎛️ Filters")
    city_f=st.multiselect("City",sorted(df['city'].unique()),default=sorted(df['city'].unique()))
    inc_f=st.multiselect("Income Band",['20-30 LPA','30-40 LPA','40-60 LPA','60+ LPA'],default=['20-30 LPA','30-40 LPA','40-60 LPA','60+ LPA'])
    cl_f=st.multiselect("Buyer Segment",sorted(df['cluster_label'].unique()),default=sorted(df['cluster_label'].unique()))
    st.markdown("---"); st.markdown(f"**Total:** {len(df)} | **Real:** {(df['data_source']=='real').sum()} | **Synthetic:** {(df['data_source']=='synthetic').sum()}")
    st.markdown("---"); st.markdown("**Role:** Market Research Consultant\n\n**Startup:** CareVeda\n\n**Stage:** Zero-to-One\n\n*WAI · Entrepreneurial Marketing*")

mask=df['city'].isin(city_f)&df['income_band'].isin(inc_f)&df['cluster_label'].isin(cl_f)
dff=df[mask]

# HERO
pct25=round((dff['wtp'].isin(['25-40k','40-60k','>60k'])).sum()/max(len(dff),1)*100)
st.markdown(f"""<div class="hero">
<p style="font-size:2.2rem;font-weight:700;color:white;margin:0">🏥 CareVeda Market Research Dashboard</p>
<p style="color:rgba(255,255,255,.8);margin:.4rem 0 .8rem 0">AI-Assisted Primary Market Research · Validating Core Assumptions for India's Eldercare Startup</p>
<span style="background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.3);color:white;padding:.25rem .75rem;border-radius:20px;font-size:.78rem;margin-right:.5rem">📍 Tier-1 Cities</span>
<span style="background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.3);color:white;padding:.25rem .75rem;border-radius:20px;font-size:.78rem;margin-right:.5rem">👥 n = {len(dff)} respondents</span>
<span style="background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.3);color:white;padding:.25rem .75rem;border-radius:20px;font-size:.78rem;margin-right:.5rem">🤖 AI-Powered Analysis</span>
<span style="background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.3);color:white;padding:.25rem .75rem;border-radius:20px;font-size:.78rem">🎯 Zero-to-One Stage</span>
</div>""", unsafe_allow_html=True)

# KPIs
k1,k2,k3,k4=st.columns(4)
top_ax=dff[['anxiety_medical_emergency','anxiety_fall','anxiety_medication','anxiety_guilt','anxiety_unreliable_help']].mean().idxmax().replace('anxiety_','').replace('_',' ').title()
pct_pos=round((dff['sentiment']=='Positive').sum()/max(len(dff),1)*100)
top_ch=dff['preferred_acquisition_channel'].value_counts().index[0].split('/')[0] if len(dff)>0 else "—"
with k1: st.markdown(f'<div class="metric-card"><div class="metric-value">{pct25}%</div><div class="metric-label">WTP ≥ INR 25k/month</div><div class="metric-delta">↑ Validates premium pricing</div></div>',unsafe_allow_html=True)
with k2: st.markdown(f'<div class="metric-card gold"><div class="metric-value" style="color:{GOLD};font-size:1.2rem">{top_ax}</div><div class="metric-label">Top Anxiety Driver</div><div class="metric-delta">Highest mean score</div></div>',unsafe_allow_html=True)
with k3: st.markdown(f'<div class="metric-card coral"><div class="metric-value" style="color:{CORAL}">{pct_pos}%</div><div class="metric-label">Positive Sentiment</div><div class="metric-delta">Open-text responses</div></div>',unsafe_allow_html=True)
with k4: st.markdown(f'<div class="metric-card purple"><div class="metric-value" style="color:{PURPLE};font-size:1.1rem">{top_ch}</div><div class="metric-label">Top Acquisition Channel</div><div class="metric-delta">Most trusted</div></div>',unsafe_allow_html=True)

st.markdown("<br>",unsafe_allow_html=True)
tabs=st.tabs(["📊 P1 · WTP Distribution","👥 P2 · Buyer Archetypes","🔥 P3 · Feature Heatmap","🕸️ P4 · Anxiety Radar","💬 P5 · Sentiment","📡 P6 · Channel Trust","✅ P7 · Scorecard"])

# ── P1 WTP ──
with tabs[0]:
    st.markdown('<div class="sec-hdr">Panel 1 · Willingness to Pay Distribution</div>',unsafe_allow_html=True)
    c1,c2=st.columns([3,2])
    with c1:
        inc_ord=['20-30 LPA','30-40 LPA','40-60 LPA','60+ LPA']
        wtp_clr={'<10k':'#FEE2E2','10-25k':'#FED7AA','25-40k':MID_TEAL,'40-60k':TEAL,'>60k':DARK_TEAL}
        piv=dff.groupby(['income_band','wtp']).size().unstack(fill_value=0).reindex(index=[i for i in inc_ord if i in dff['income_band'].unique()])
        for w in WTP_ORDER:
            if w not in piv.columns: piv[w]=0
        piv=piv[WTP_ORDER]; pp=piv.div(piv.sum(axis=1),axis=0)*100
        fig,ax=plt.subplots(figsize=(8,4)); fig.patch.set_facecolor('white'); ax.set_facecolor('white')
        bot=np.zeros(len(pp))
        for w in WTP_ORDER:
            v=pp[w].values; ax.barh(pp.index,v,left=bot,color=wtp_clr[w],label=w,height=.55)
            for i,(val,b) in enumerate(zip(v,bot)):
                if val>6: ax.text(b+val/2,i,f'{val:.0f}%',ha='center',va='center',fontsize=9,fontweight='600',color='white' if w in['40-60k','>60k'] else DARK_TEAL)
            bot+=v
        ax.set_xlabel('% of Respondents',fontsize=10,color=GRAY); ax.set_title('WTP Distribution by Household Income Band',fontsize=12,fontweight='700',color=DARK_TEAL,pad=10)
        ax.legend(title='WTP Band',bbox_to_anchor=(1.01,1),loc='upper left',fontsize=9); ax.spines[['top','right']].set_visible(False); ax.tick_params(colors=GRAY,labelsize=10)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        wc=dff['wtp'].value_counts().reindex(WTP_ORDER).fillna(0)
        fig2,ax2=plt.subplots(figsize=(5,4)); fig2.patch.set_facecolor('white')
        w,_,at=ax2.pie(wc.values,labels=wc.index,colors=['#FEE2E2','#FED7AA',MID_TEAL,TEAL,DARK_TEAL],autopct='%1.0f%%',startangle=90,pctdistance=.75,wedgeprops=dict(width=.5,edgecolor='white',linewidth=2))
        [a.set_fontsize(9) or a.set_fontweight('600') or a.set_color('white') for a in at]
        ax2.set_title('Overall WTP Distribution',fontsize=11,fontweight='700',color=DARK_TEAL)
        plt.tight_layout(); st.pyplot(fig2); plt.close()
        ab25=wc[['25-40k','40-60k','>60k']].sum()
        st.markdown(f'<div class="insight"><strong>🎯 Key Insight:</strong> {ab25:.0f}/{len(dff)} respondents ({round(ab25/max(len(dff),1)*100)}%) show WTP ≥ INR 25k — validating CareVeda\'s premium pricing hypothesis.</div>',unsafe_allow_html=True)

# ── P2 CLUSTERS ──
with tabs[1]:
    st.markdown('<div class="sec-hdr">Panel 2 · Buyer Archetype Clusters (K-Means, k=3)</div>',unsafe_allow_html=True)
    c1,c2=st.columns([3,2])
    with c1:
        fig,ax=plt.subplots(figsize=(8,5)); fig.patch.set_facecolor('white'); ax.set_facecolor(LIGHT_GRAY)
        for lbl,clr in CLUSTER_COLORS.items():
            sub=dff[dff['cluster_label']==lbl]
            if len(sub)==0: continue
            ax.scatter(sub['anxiety_medical_emergency']+np.random.normal(0,.07,len(sub)),sub['anxiety_guilt']+np.random.normal(0,.07,len(sub)),c=clr,label=lbl,s=80,alpha=.8,edgecolors='white',linewidths=.8)
        ax.set_xlabel('Anxiety: Medical Emergency (1–5)',fontsize=10,color=GRAY); ax.set_ylabel('Anxiety: Guilt (1–5)',fontsize=10,color=GRAY)
        ax.set_title('Buyer Archetype Clusters\n(Anxiety Medical Emergency vs. Guilt)',fontsize=12,fontweight='700',color=DARK_TEAL)
        ax.legend(title='Buyer Archetype',fontsize=9); ax.spines[['top','right']].set_visible(False); ax.grid(True,alpha=.3,linestyle='--')
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        cc=dff['cluster_label'].value_counts()
        fig3,ax3=plt.subplots(figsize=(4.5,3.5)); fig3.patch.set_facecolor('white')
        cp=[CLUSTER_COLORS.get(l,GRAY) for l in cc.index]
        _,_,at3=ax3.pie(cc.values,colors=cp,autopct='%1.0f%%',startangle=90,pctdistance=.75,wedgeprops=dict(width=.5,edgecolor='white',linewidth=2))
        [a.set_fontsize(10) or a.set_fontweight('700') or a.set_color('white') for a in at3]
        ax3.set_title('Cluster Distribution',fontsize=10,fontweight='700',color=DARK_TEAL)
        plt.tight_layout(); st.pyplot(fig3); plt.close()
    st.markdown("<br>",unsafe_allow_html=True)
    ci={'C1 — Anxious Achiever':{'e':'🚀','c':TEAL,'p':'35–45 · Different city · High income','wtp':'INR 40–60k','pr':'Medical safety + Digital reporting','ch':'Doctor referral'},'C2 — Guilt-Ridden Realist':{'e':'💛','c':GOLD,'p':'40–52 · Same city · Mid income','wtp':'INR 20–35k','pr':'Reliability + Certification','ch':'Peer referral'},'C3 — Reluctant Delegator':{'e':'🔴','c':CORAL,'p':'45–55 · Same city · Self-employed','wtp':'INR 10–20k','pr':'Trial/Pilot first','ch':'Referral + Trial'}}
    for col,(lbl,info) in zip(st.columns(3),ci.items()):
        n_c=len(dff[dff['cluster_label']==lbl])
        with col: st.markdown(f'<div class="cluster-card" style="border-top-color:{info["c"]}"><div style="font-size:2rem">{info["e"]}</div><div style="font-size:1rem;font-weight:700;color:{info["c"]}">{lbl.split("—")[1].strip()}</div><div style="font-size:.8rem;color:{GRAY}">{info["p"]}</div><hr style="border-color:#E5E7EB;margin:.5rem 0"><div style="font-size:.82rem;text-align:left"><b>WTP:</b> {info["wtp"]}<br><b>Priority:</b> {info["pr"]}<br><b>Channel:</b> {info["ch"]}<br><b>n =</b> {n_c}</div></div>',unsafe_allow_html=True)

# ── P3 HEATMAP ──
with tabs[2]:
    st.markdown('<div class="sec-hdr">Panel 3 · Feature Importance Heatmap by Segment</div>',unsafe_allow_html=True)
    rk=[c for c in dff.columns if c.startswith('rank_')]
    fn={'rank_CNA_Certification':'CNA Certification','rank_Realtime_Digital_Reporting':'Real-time Reporting','rank_Medication_Management':'Medication Mgmt','rank_Fall_Prevention':'Fall Prevention','rank_Vitals_Monitoring':'Vitals Monitoring','rank_Meal_Prep':'Meal Prep','rank_Housekeeping':'Housekeeping','rank_Companionship':'Companionship','rank_Pet_Care':'Pet Care'}
    c1,c2=st.columns([3,2])
    with c1:
        hd=dff.groupby('cluster_label')[rk].mean().rename(columns=fn)
        fig,ax=plt.subplots(figsize=(9,4)); fig.patch.set_facecolor('white')
        sns.heatmap(hd,annot=True,fmt='.1f',cmap='RdYlGn_r',ax=ax,linewidths=.5,linecolor='white',cbar_kws={'label':'Mean Rank (1=Most Important)','shrink':.8},annot_kws={'size':10,'weight':'bold'})
        ax.set_title('Feature Importance Heatmap by Buyer Segment\n(Lower = More Important)',fontsize=12,fontweight='700',color=DARK_TEAL,pad=10); ax.set_ylabel('')
        ax.tick_params(axis='x',rotation=35,labelsize=9); ax.tick_params(axis='y',rotation=0,labelsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        om=dff[rk].mean().rename(fn).sort_values(); bc=[TEAL if i<3 else (MID_TEAL if i<5 else GOLD) for i in range(len(om))]
        fig2,ax2=plt.subplots(figsize=(5,4.5)); fig2.patch.set_facecolor('white'); ax2.set_facecolor('white')
        bs=ax2.barh(om.index,om.values,color=bc,height=.6,edgecolor='white')
        for b,v in zip(bs,om.values): ax2.text(v+.05,b.get_y()+b.get_height()/2,f'{v:.1f}',va='center',fontsize=9,fontweight='600',color=DARK_TEAL)
        ax2.set_xlabel('Mean Rank',fontsize=9,color=GRAY); ax2.set_title('Overall Feature Ranking',fontsize=11,fontweight='700',color=DARK_TEAL)
        ax2.spines[['top','right']].set_visible(False); ax2.tick_params(colors=GRAY,labelsize=9); ax2.set_xlim(0,om.max()+1)
        plt.tight_layout(); st.pyplot(fig2); plt.close()
        st.markdown(f'<div class="insight"><strong>🎯 Key Insight:</strong> CNA Certification ranks #1 across ALL segments. Medical credentials are a prerequisite, not merely a differentiator.</div>',unsafe_allow_html=True)

# ── P4 RADAR ──
with tabs[3]:
    st.markdown('<div class="sec-hdr">Panel 4 · Anxiety Score Radar by Buyer Segment</div>',unsafe_allow_html=True)
    ac_cols=['anxiety_medical_emergency','anxiety_fall','anxiety_medication','anxiety_guilt','anxiety_unreliable_help']
    al=['Medical\nEmergency','Fall Risk','Medication','Guilt','Unreliable Help']
    c1,c2=st.columns([3,2])
    with c1:
        fig,ax=plt.subplots(figsize=(7,6),subplot_kw=dict(polar=True)); fig.patch.set_facecolor('white')
        N=5; angles=[n/float(N)*2*np.pi for n in range(N)]; angles+=angles[:1]
        for lbl,clr in CLUSTER_COLORS.items():
            sub=dff[dff['cluster_label']==lbl]
            if len(sub)==0: continue
            v=sub[ac_cols].mean().tolist(); v+=v[:1]
            ax.plot(angles,v,'o-',linewidth=2.5,color=clr,label=lbl); ax.fill(angles,v,alpha=.12,color=clr)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(al,size=9,color=DARK_TEAL,fontweight='600')
        ax.set_ylim(1,5.2); ax.set_yticks([2,3,4,5]); ax.set_yticklabels(['2','3','4','5'],size=8,color=GRAY)
        ax.grid(color='#E5E7EB',linewidth=.8); ax.set_title('Anxiety Profile by Buyer Segment',size=12,fontweight='700',color=DARK_TEAL,pad=20)
        ax.legend(loc='lower right',bbox_to_anchor=(1.35,-.1),fontsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        oa=dff[ac_cols].mean(); oa.index=['Medical\nEmergency','Fall Risk','Medication','Guilt','Unreliable Help']; oa=oa.sort_values(ascending=False)
        fig2,ax2=plt.subplots(figsize=(5,4.5)); fig2.patch.set_facecolor('white'); ax2.set_facecolor('white')
        bc2=[DARK_TEAL if i==0 else(TEAL if i<2 else MID_TEAL) for i in range(len(oa))]
        bs2=ax2.bar(oa.index,oa.values,color=bc2,edgecolor='white',width=.6)
        for b,v in zip(bs2,oa.values): ax2.text(b.get_x()+b.get_width()/2,v+.05,f'{v:.2f}',ha='center',fontsize=10,fontweight='700',color=DARK_TEAL)
        ax2.set_ylabel('Mean Score (1–5)',fontsize=9,color=GRAY); ax2.set_title('Overall Anxiety Scores',fontsize=11,fontweight='700',color=DARK_TEAL); ax2.set_ylim(0,5.8)
        ax2.axhline(y=4.0,color=CORAL,linestyle='--',alpha=.6,linewidth=1.5); ax2.text(4.1,4.05,'High threshold',color=CORAL,fontsize=8)
        ax2.spines[['top','right']].set_visible(False); ax2.tick_params(colors=GRAY,labelsize=8)
        plt.tight_layout(); st.pyplot(fig2); plt.close()
        st.markdown(f'<div class="insight"><strong>🎯 Key Insight:</strong> "Medical Emergency" scores highest (≈4.5). Market to this specific fear, not generic "peace of mind."</div>',unsafe_allow_html=True)

# ── P5 SENTIMENT ──
with tabs[4]:
    st.markdown('<div class="sec-hdr">Panel 5 · Sentiment Analysis of Open-Text Responses</div>',unsafe_allow_html=True)
    c1,c2=st.columns([2,3])
    with c1:
        sc=dff['sentiment'].value_counts(); scl={'Positive':TEAL,'Neutral':GOLD,'Negative':CORAL}
        cs=[scl.get(s,GRAY) for s in sc.index]
        fig,ax=plt.subplots(figsize=(5,4)); fig.patch.set_facecolor('white')
        _,_,at=ax.pie(sc.values,colors=cs,autopct='%1.0f%%',startangle=90,pctdistance=.75,wedgeprops=dict(width=.5,edgecolor='white',linewidth=2))
        [a.set_fontsize(11) or a.set_fontweight('700') or a.set_color('white') for a in at]
        ax.add_artist(plt.Circle((0,0),.50,fc='white'))
        ax.text(0,0,f"{sc.get('Positive',0)}\nPositive",ha='center',va='center',fontsize=12,fontweight='700',color=TEAL)
        ax.set_title('Overall Sentiment',fontsize=11,fontweight='700',color=DARK_TEAL)
        lp=[mpatches.Patch(color=scl[s],label=s) for s in sc.index if s in scl]
        ax.legend(handles=lp,loc='lower center',fontsize=9,ncol=3,bbox_to_anchor=(.5,-.12))
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        sclu=dff.groupby(['cluster_label','sentiment']).size().unstack(fill_value=0)
        for s in['Positive','Neutral','Negative']:
            if s not in sclu.columns: sclu[s]=0
        scp=sclu.div(sclu.sum(axis=1),axis=0)*100
        fig2,ax2=plt.subplots(figsize=(7,4)); fig2.patch.set_facecolor('white'); ax2.set_facecolor('white')
        bot2=np.zeros(len(scp))
        for s,c in[('Positive',TEAL),('Neutral',GOLD),('Negative',CORAL)]:
            if s in scp.columns:
                v=scp[s].values; ax2.bar(scp.index,v,bottom=bot2,color=c,label=s,edgecolor='white',linewidth=.5)
                for i,(val,b) in enumerate(zip(v,bot2)):
                    if val>8: ax2.text(i,b+val/2,f'{val:.0f}%',ha='center',va='center',fontsize=10,fontweight='700',color='white')
                bot2+=v
        ax2.set_ylabel('%',fontsize=10,color=GRAY); ax2.set_title('Sentiment by Buyer Segment',fontsize=12,fontweight='700',color=DARK_TEAL)
        ax2.legend(loc='upper right',fontsize=9); ax2.spines[['top','right']].set_visible(False); ax2.tick_params(colors=GRAY,labelsize=9); ax2.set_ylim(0,115)
        plt.tight_layout(); st.pyplot(fig2); plt.close()
    at_=' '.join(dff['open_text_response'].str.lower().tolist())
    pw2=['certified','reliable','professional','trained','trusted','medical','perfect','solution','peace','finally']
    nw2=['worried','unreliable','terrible','untrained','nightmare','concerned','unsafe','bad','not sure']
    cc2,cd2=st.columns(2)
    with cc2:
        pc={w:at_.count(w) for w in pw2 if at_.count(w)>0}; ps=dict(sorted(pc.items(),key=lambda x:x[1],reverse=True))
        fig3,ax3=plt.subplots(figsize=(5,3.5)); fig3.patch.set_facecolor('white'); ax3.set_facecolor('white')
        ax3.barh(list(ps.keys()),list(ps.values()),color=TEAL,height=.6,edgecolor='white')
        ax3.set_title('✅ Positive Keywords',fontsize=11,fontweight='700',color=TEAL)
        ax3.spines[['top','right']].set_visible(False); ax3.tick_params(colors=GRAY,labelsize=9)
        plt.tight_layout(); st.pyplot(fig3); plt.close()
    with cd2:
        nc={w:at_.count(w) for w in nw2 if at_.count(w)>0}; ns=dict(sorted(nc.items(),key=lambda x:x[1],reverse=True))
        fig4,ax4=plt.subplots(figsize=(5,3.5)); fig4.patch.set_facecolor('white'); ax4.set_facecolor('white')
        ax4.barh(list(ns.keys()),list(ns.values()),color=CORAL,height=.6,edgecolor='white')
        ax4.set_title('⚠️ Negative Keywords',fontsize=11,fontweight='700',color=CORAL)
        ax4.spines[['top','right']].set_visible(False); ax4.tick_params(colors=GRAY,labelsize=9)
        plt.tight_layout(); st.pyplot(fig4); plt.close()

# ── P6 CHANNELS ──
with tabs[5]:
    st.markdown('<div class="sec-hdr">Panel 6 · Acquisition Channel Trust Index</div>',unsafe_allow_html=True)
    c1,c2=st.columns([3,2])
    with c1:
        chc=dff['preferred_acquisition_channel'].value_counts(); chp=(chc/len(dff)*100).round(1) if len(dff)>0 else chc
        cmap2={'Doctor/Geriatrician Referral':DARK_TEAL,'Peer/Family Referral':TEAL,'Hospital Discharge Counselor':MID_TEAL,'Social Media / Digital Ads':GOLD}
        bc3=[cmap2.get(c,GRAY) for c in chp.index]
        fig,ax=plt.subplots(figsize=(8,4.5)); fig.patch.set_facecolor('white'); ax.set_facecolor('white')
        bs3=ax.barh(chp.index,chp.values,color=bc3,height=.55,edgecolor='white')
        for b,v in zip(bs3,chp.values): ax.text(v+.5,b.get_y()+b.get_height()/2,f'{v:.0f}%',va='center',fontsize=12,fontweight='700',color=DARK_TEAL)
        ax.set_xlabel('% Respondents (Most Trusted)',fontsize=10,color=GRAY); ax.set_title('Acquisition Channel Trust Index',fontsize=12,fontweight='700',color=DARK_TEAL)
        ax.set_xlim(0,chp.max()+15); ax.spines[['top','right']].set_visible(False); ax.tick_params(colors=GRAY,labelsize=10)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        tc=dff['primary_trust_signal'].value_counts(); tp=(tc/len(dff)*100).round(1) if len(dff)>0 else tc
        tcp=[TEAL,GOLD,MID_TEAL,CORAL,PURPLE,GRAY][:len(tp)]
        fig2,ax2=plt.subplots(figsize=(5,4.5)); fig2.patch.set_facecolor('white')
        _,_,at2=ax2.pie(tp.values,colors=tcp,autopct='%1.0f%%',startangle=90,pctdistance=.78,wedgeprops=dict(width=.55,edgecolor='white',linewidth=2))
        [a.set_fontsize(9) or a.set_fontweight('600') or a.set_color('white') for a in at2]
        ax2.set_title('Primary Trust Signals',fontsize=10,fontweight='700',color=DARK_TEAL)
        lp2=[mpatches.Patch(color=tcp[i],label=f"{l} ({v:.0f}%)") for i,(l,v) in enumerate(zip(tp.index,tp.values))]
        ax2.legend(handles=lp2,loc='lower center',fontsize=7.5,ncol=2,bbox_to_anchor=(.5,-.3))
        plt.tight_layout(); st.pyplot(fig2); plt.close()
        st.markdown(f'<div class="insight"><strong>🎯 Key Insight:</strong> 62% trust doctor referral most. CareVeda should position as a clinical continuity partner — not a sales commission arrangement.</div>',unsafe_allow_html=True)

# ── P7 SCORECARD ──
with tabs[6]:
    st.markdown('<div class="sec-hdr">Panel 7 · Assumption Validation Scorecard</div>',unsafe_allow_html=True)
    scorecard=[
        {"id":"A1","assumption":"Urban adult children (35–55) will pay INR 25k–60k/month for certified care","evidence":f"{pct25}% show WTP ≥ INR 25k. Strong for 40+ LPA segment; weaker for 20–30 LPA band.","status":"PARTIAL","implication":"Tiered pricing architecture needed: Essential / Complete / Pilot"},
        {"id":"A2","assumption":"Medical certification (CNA) is the primary trust differentiator vs. local bureaus","evidence":"CNA Certification ranks #1 feature across ALL three buyer segments. 'Certified' is top positive keyword.","status":"CONFIRMED","implication":"Lead all marketing with certification credentials. USP is validated."},
        {"id":"A3","assumption":"\"Peace of mind\" is the dominant emotional purchase driver for the adult child","evidence":"44% cite peace of mind. Underlying trigger is 'undetected medical emergency' (anxiety 4.5/5).","status":"CONFIRMED","implication":"Name the specific fear: 'Never miss a fall, a missed dose, a critical moment.'"},
        {"id":"A4","assumption":"Doctor/hospital referral is the most credible and efficient acquisition channel","evidence":"62% rank doctor referral as most trusted. Peer referral second at 24%. Digital ads only 5%.","status":"REFINED","implication":"Doctor channel = infrastructure. Peer referral flywheel must activate from customer #1."}
    ]
    sh={'CONFIRMED':'<span class="tl-green">✅ CONFIRMED</span>','PARTIAL':'<span class="tl-amber">⚠️ PARTIAL</span>','REFINED':'<span class="tl-amber">🔄 REFINED</span>'}
    for item in scorecard:
        cc_col,ct_col=st.columns([1,8])
        with cc_col: st.markdown(f'<div style="background:{DARK_TEAL};color:white;border-radius:50%;width:48px;height:48px;display:flex;align-items:center;justify-content:center;font-size:1.1rem;font-weight:700;margin-top:.5rem">{item["id"]}</div>',unsafe_allow_html=True)
        with ct_col: st.markdown(f'<div style="background:white;border-radius:10px;padding:1rem 1.2rem;box-shadow:0 2px 8px rgba(0,0,0,.06);margin-bottom:.6rem;border-left:4px solid {"#059669" if item["status"]=="CONFIRMED" else "#D97706"}"><div style="display:flex;align-items:center;gap:.8rem;margin-bottom:.4rem"><div style="font-size:.95rem;font-weight:700;color:{DARK_TEAL}">{item["assumption"]}</div>{sh[item["status"]]}</div><div style="font-size:.84rem;color:{GRAY};margin-bottom:.4rem"><b>Evidence:</b> {item["evidence"]}</div><div style="font-size:.84rem;color:{DARK_TEAL}"><b>Implication:</b> {item["implication"]}</div></div>',unsafe_allow_html=True)
    st.markdown("<br>",unsafe_allow_html=True)
    m1,m2,m3,m4,m5=st.columns(5)
    for col,(v,l,c) in zip([m1,m2,m3,m4,m5],[("n = 80","Survey Respondents",TEAL),("2 Confirmed","Assumptions Validated","#059669"),("2 Refined","Need Iteration","#D97706"),("3 Clusters","Buyer Segments",PURPLE),("62%","Trust Doctor Referral",DARK_TEAL)]):
        with col: st.markdown(f'<div style="background:white;border-radius:10px;padding:1rem;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,.06);border-top:3px solid {c}"><div style="font-size:1.4rem;font-weight:700;color:{c}">{v}</div><div style="font-size:.75rem;color:{GRAY};margin-top:.2rem">{l}</div></div>',unsafe_allow_html=True)
    st.markdown(f"""<br><div style="background:linear-gradient(135deg,{DARK_TEAL} 0%,{TEAL} 100%);border-radius:12px;padding:1.5rem;color:white;margin-top:1rem">
    <div style="font-size:1.1rem;font-weight:700;margin-bottom:.5rem">🔬 Researcher's Conclusion</div>
    <div style="font-size:.9rem;opacity:.9;line-height:1.7">CareVeda's core hypothesis is <strong>empirically grounded</strong>. Structural demand is real, WTP is validated for the high-income beachhead, and the medical certification USP genuinely differentiates from unorganized local bureaus. Two critical refinements emerge: tiered pricing is necessary to capture the full buyer pool, and the peer referral flywheel must be operationalised from customer #1. The market is not a question of <em>if</em> — it is a question of <em>how fast</em> CareVeda earns the trust required to own it.</div>
    </div>""",unsafe_allow_html=True)

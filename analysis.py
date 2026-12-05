import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import *
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
sns.set_style('whitegrid')
R={}
x=pd.ExcelFile('online_retail_II.xlsx'); a=x.parse('Year 2009-2010'); b=x.parse('Year 2010-2011')
raw=pd.concat([a,b]); R['raw']=len(raw)
d=raw.drop_duplicates(); R['dup']=len(raw)-len(d)
R['na_desc']=int(d.Description.isna().sum()); R['na_cust']=int(d['Customer ID'].isna().sum())
d=d.copy(); d['Invoice']=d.Invoice.astype(str); d['StockCode']=d.StockCode.astype(str)
R['cancel']=int(d.Invoice.str.startswith('C').sum())
R['qty_neg']=int(((d.Quantity<=0)&~d.Invoice.str.startswith('C')).sum())
R['price_le0']=int((d.Price<=0).sum())
d=d[~d.Invoice.str.startswith('C')]
d=d[(d.Quantity>0)&(d.Price>0)]
nonprod=d.StockCode.str.match(r'^(POST|DOT|M|C2|D|S|BANK CHARGES|ADJUST|AMAZONFEE|PADS|B|CRUK|TEST\d*)$',case=False)|d.StockCode.str.startswith('gift_')
R['nonprod']=int(nonprod.sum()); d=d[~nonprod]
R['after_tx']=len(d)
d=d.dropna(subset=['Customer ID']); d['Customer ID']=d['Customer ID'].astype(int)
R['clean']=len(d); R['clean_cust']=int(d['Customer ID'].nunique()); R['clean_inv']=int(d.Invoice.nunique())
R['clean_prod']=int(d.StockCode.nunique()); R['countries']=int(d.Country.nunique())
d['Revenue']=d.Quantity*d.Price
R['start']=str(d.InvoiceDate.min()); R['end']=str(d.InvoiceDate.max()); R['revenue']=float(d.Revenue.sum())
R['uk_share']=float(d[d.Country=='United Kingdom'].Revenue.sum()/d.Revenue.sum())
# EDA figs
m=d.set_index('InvoiceDate').Revenue.resample('MS').sum()
fig,ax=plt.subplots(figsize=(8,3.4)); (m/1e3).plot(ax=ax,color='#1F4E79',marker='o'); ax.set_ylabel('Pendapatan (ribu GBP)'); ax.set_xlabel('Bulan'); ax.set_title('Tren pendapatan bulanan'); plt.tight_layout(); plt.savefig('f_trend.png',dpi=160); plt.close()
c=d.groupby('Country').Revenue.sum().sort_values(ascending=False).head(10)[::-1]
fig,ax=plt.subplots(figsize=(8,3.6)); (c/1e3).plot.barh(ax=ax,color='#2E75B6'); ax.set_xlabel('Pendapatan (ribu GBP)'); ax.set_title('10 negara dengan pendapatan tertinggi'); plt.tight_layout(); plt.savefig('f_country.png',dpi=160); plt.close()

# ---------- Supervised: prediksi pembelian ulang 90 hari ----------
cut=pd.Timestamp('2011-09-10'); end=cut+pd.Timedelta(days=91)
R['cut']=str(cut.date()); R['tend']=str(d.InvoiceDate.max().date())
obs=d[d.InvoiceDate<cut]; fut=d[(d.InvoiceDate>=cut)&(d.InvoiceDate<end)]
g=obs.groupby('Customer ID')
F=pd.DataFrame({
 'Recency':(cut-g.InvoiceDate.max()).dt.days,
 'Frequency':g.Invoice.nunique(),
 'Monetary':g.Revenue.sum(),
 'Tenure':(cut-g.InvoiceDate.min()).dt.days,
 'AvgBasket':g.apply(lambda x:x.groupby('Invoice').Revenue.sum().mean()),
 'AvgItems':g.apply(lambda x:x.groupby('Invoice').Quantity.sum().mean()),
 'UniqueProducts':g.StockCode.nunique(),
 'AvgPrice':g.Price.mean(),
 'Country_UK':g.Country.agg(lambda x:int((x=='United Kingdom').mean()>0.5)),
})
last90=obs[obs.InvoiceDate>=cut-pd.Timedelta(days=90)].groupby('Customer ID').Invoice.nunique()
F['Freq_Last90']=last90.reindex(F.index).fillna(0)
F['AvgGapDays']=g.apply(lambda x: x.drop_duplicates('Invoice').InvoiceDate.sort_values().diff().dt.days.mean()).fillna(F.Tenure)
F['Target']=F.index.isin(fut['Customer ID'].unique()).astype(int)
R['n_cust']=len(F); R['pos']=int(F.Target.sum()); R['pos_rate']=float(F.Target.mean())
F.to_csv('features.csv')
feats=[c for c in F.columns if c!='Target']
X=F[feats].copy()
for c in ['Frequency','Monetary','AvgBasket','AvgItems','UniqueProducts','AvgPrice']: X[c]=np.log1p(X[c])
y=F.Target
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
sc=StandardScaler().fit(Xtr)
lr=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42).fit(sc.transform(Xtr),ytr)
rf=RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=-1).fit(Xtr,ytr)
res={}
for n,mod,Xt in [('Logistic Regression',lr,sc.transform(Xte)),('Random Forest',rf,Xte)]:
    p=mod.predict(Xt); pr=mod.predict_proba(Xt)[:,1]
    res[n]=dict(acc=accuracy_score(yte,p),prec=precision_score(yte,p),rec=recall_score(yte,p),f1=f1_score(yte,p),auc=roc_auc_score(yte,pr),cm=confusion_matrix(yte,p).tolist(),pr=pr)
from sklearn.model_selection import cross_val_score, StratifiedKFold
cv=StratifiedKFold(5,shuffle=True,random_state=42)
from sklearn.pipeline import make_pipeline
res['Logistic Regression']['cv']=cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced')),X,y,cv=cv,scoring='roc_auc')
res['Random Forest']['cv']=cross_val_score(RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=-1),X,y,cv=cv,scoring='roc_auc')
R['sup']={n:{k:(float(v) if not isinstance(v,(list,np.ndarray)) else None) for k,v in r.items() if k not in('pr','cm','cv')} for n,r in res.items()}
for n in res: R['sup'][n]['cm']=res[n]['cm']; R['sup'][n]['cv_mean']=float(res[n]['cv'].mean()); R['sup'][n]['cv_std']=float(res[n]['cv'].std())
R['ntrain']=len(Xtr); R['ntest']=len(Xte)
fig,ax=plt.subplots(figsize=(5.2,4.4))
for n,r in res.items():
    fpr,tpr,_=roc_curve(yte,r['pr']); ax.plot(fpr,tpr,label=f"{n} (AUC={r['auc']:.3f})")
ax.plot([0,1],[0,1],'k--',lw=.8); ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate'); ax.set_title('Kurva ROC'); ax.legend(loc='lower right'); plt.tight_layout(); plt.savefig('f_roc.png',dpi=160); plt.close()
fig,axs=plt.subplots(1,2,figsize=(8,3.4))
for ax,(n,r) in zip(axs,res.items()):
    sns.heatmap(np.array(r['cm']),annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,xticklabels=['Tidak beli','Beli'],yticklabels=['Tidak beli','Beli']); ax.set_title(n); ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual')
plt.tight_layout(); plt.savefig('f_cm.png',dpi=160); plt.close()
imp=pd.Series(rf.feature_importances_,index=feats).sort_values()
fig,ax=plt.subplots(figsize=(6.4,3.8)); imp.plot.barh(ax=ax,color='#1F4E79'); ax.set_title('Feature importance Random Forest'); plt.tight_layout(); plt.savefig('f_imp.png',dpi=160); plt.close()
R['imp']=imp.sort_values(ascending=False).round(4).to_dict()
coef=pd.Series(lr.coef_[0],index=feats).sort_values(key=abs,ascending=False); R['coef']=coef.round(3).to_dict()
R['tgt_by_freq']=F.groupby(pd.cut(F.Frequency,[0,1,2,5,10,1000])).Target.mean().round(3).astype(float).to_dict().__repr__()

# ---------- Unsupervised: K-Means RFM (seluruh pelanggan, seluruh periode) ----------
snap=d.InvoiceDate.max()+pd.Timedelta(days=1)
gg=d.groupby('Customer ID')
rfm=pd.DataFrame({'Recency':(snap-gg.InvoiceDate.max()).dt.days,'Frequency':gg.Invoice.nunique(),'Monetary':gg.Revenue.sum()})
Z=StandardScaler().fit_transform(np.log1p(rfm))
ks=range(2,9); inertia=[];sil=[]
for k in ks:
    km=KMeans(k,n_init=10,random_state=42).fit(Z); inertia.append(km.inertia_); sil.append(silhouette_score(Z,km.labels_))
R['sil']=dict(zip(map(int,ks),map(float,sil)))
fig,axs=plt.subplots(1,2,figsize=(8,3.2)); axs[0].plot(list(ks),inertia,'o-',color='#1F4E79'); axs[0].set_title('Elbow (inertia)'); axs[0].set_xlabel('k'); axs[1].plot(list(ks),sil,'o-',color='#C55A11'); axs[1].set_title('Silhouette score'); axs[1].set_xlabel('k'); plt.tight_layout(); plt.savefig('f_elbow.png',dpi=160); plt.close()
K=4; km=KMeans(K,n_init=10,random_state=42).fit(Z); rfm['Cluster']=km.labels_
R['k']=K; R['sil_k']=float(silhouette_score(Z,km.labels_)); R['dbi']=float(davies_bouldin_score(Z,km.labels_))
prof=rfm.groupby('Cluster').agg(N=('Recency','size'),Recency=('Recency','mean'),Frequency=('Frequency','mean'),Monetary=('Monetary','mean'),MonetarySum=('Monetary','sum'))
prof['PctCust']=prof.N/prof.N.sum()*100; prof['PctRev']=prof.MonetarySum/prof.MonetarySum.sum()*100
prof=prof.sort_values('Monetary',ascending=False); R['prof']=prof.round(2).reset_index().to_dict('records')
rfm.to_csv('rfm_clusters.csv')
pc=PCA(2,random_state=42).fit(Z); P=pc.transform(Z); R['pca_var']=pc.explained_variance_ratio_.tolist()
fig,ax=plt.subplots(figsize=(6.2,4.4)); sc_=ax.scatter(P[:,0],P[:,1],c=rfm.Cluster,cmap='tab10',s=7,alpha=.7); ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_title('Visualisasi cluster (PCA)'); ax.legend(*sc_.legend_elements(),title='Cluster'); plt.tight_layout(); plt.savefig('f_pca.png',dpi=160); plt.close()
# ARM
from mlxtend.frequent_patterns import apriori, association_rules
uk=d[d.Country=='United Kingdom']
desc=d.groupby('StockCode').Description.agg(lambda x:x.mode().iat[0] if len(x.mode()) else '')
top=uk.StockCode.value_counts().head(100).index
bk=uk[uk.StockCode.isin(top)].groupby(['Invoice','StockCode']).size().unstack(fill_value=0).gt(0)
bk=bk[bk.sum(axis=1)>=2]; R['arm_baskets']=len(bk)
fi=apriori(bk,min_support=0.02,use_colnames=True); R['arm_fi']=len(fi)
ru=association_rules(fi,metric='lift',min_threshold=1.5); ru=ru[(ru.confidence>=0.5)].sort_values('lift',ascending=False)
R['arm_rules']=len(ru)
rows=[]
for _,r in ru.head(8).iterrows():
    rows.append(dict(a=', '.join(desc[list(r.antecedents)]),c=', '.join(desc[list(r.consequents)]),sup=float(r.support),conf=float(r.confidence),lift=float(r.lift)))
R['rules']=rows
json.dump(R,open('results.json','w'),indent=1,default=str)
print(json.dumps(R,indent=1,default=str))

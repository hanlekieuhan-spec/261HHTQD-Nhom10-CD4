"""tinh_lai_so_lieu.py – Tính lại số liệu, bảng và biểu đồ của Report (Nhóm 10, Chủ đề 4).
Đầu vào (cùng thư mục): Telco-Customer-Churn.csv (dữ liệu gốc), CD4_xac-suat_xgboost_v2.csv (p_churn của TV4).
Đầu ra: thư mục ketqua/ gồm data.json (mọi bảng số liệu), f1–f7.png, Telco_Customer_Churn_Cleaned_co-co.csv (dữ liệu sạch + cột cờ).
Thư viện: pandas, numpy, scipy, scikit-learn, matplotlib. Chạy: python tinh_lai_so_lieu.py
Không huấn luyện lại mô hình: dùng p_churn đã xuất từ Mo_hinh.ipynb."""
import os, shutil
os.makedirs('ketqua', exist_ok=True)
for f in ('Telco-Customer-Churn.csv','CD4_xac-suat_xgboost_v2.csv'):
    shutil.copy(f, os.path.join('ketqua', f))
os.chdir('ketqua')
import pandas as pd, numpy as np
raw=pd.read_csv('Telco-Customer-Churn.csv')
df=raw.copy()
df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
df['TotalCharges_imputed']=df.TotalCharges.isna().astype(int)   # cột cờ cho 11 giá trị được gán
df['TotalCharges']=df.TotalCharges.fillna(0)
df['y']=(df.Churn=='Yes').astype(int)
df['tg']=pd.cut(df.tenure,[-1,12,24,48,72],labels=['0–12','13–24','25–48','49–72'])
out=df.drop(columns=['y']).rename(columns={'tg':'tenure_group'}); out['Churn']=df.y
out.to_csv('Telco_Customer_Churn_Cleaned_co-co.csv',index=False,encoding='utf-8-sig')
p=pd.read_csv('CD4_xac-suat_xgboost_v2.csv')
m=df.merge(p,on='customerID',how='left'); assert m.p_churn.notna().all() and len(m)==7043
m.to_pickle('m.pkl')

# ===== PHẦN 2: EV, độ nhạy, decile, phễu, hiệu chỉnh, kiểm định, Kaplan–Meier =====
import pandas as pd, numpy as np, json
from scipy.stats import chi2_contingency
m=pd.read_pickle('m.pkl')
N=len(m); base=m.y.mean()
def ev_run(mar=.20,r=.97,d=.01,s=.25,c=25,B=20000,df=m):
    mm=df.MonthlyCharges*mar; clv=mm*r/(1+d-r); ev=df.p_churn*clv*s-c
    t=df.assign(m_=mm,CLV=clv,EV=ev).sort_values('EV',ascending=False)
    k=int(B//c); pos=t[t.EV>0]; sel=pos.head(k)
    return t,sel,dict(n_pos=len(pos),n=len(sel),cost=len(sel)*c,EV=sel.EV.sum(),ROI=sel.EV.sum()/(len(sel)*c) if len(sel) else np.nan)
t,sel,b=ev_run(); print('BASE',b)
print('sel customers: mean p',sel.p_churn.mean(),'min p',sel.p_churn.min(),'mean MC',sel.MonthlyCharges.mean(),'mean CLV',sel.CLV.mean(),'actual churn',sel.y.mean())
print(sel.Contract.value_counts(normalize=True).round(3).to_dict()); print(sel.tg.value_counts(normalize=True).round(3).to_dict())
print('exp saved',(sel.p_churn*0.25).sum(), 'retained rev (EV+cost)',sel.EV.sum()+b['cost'])
print('PaymentMethod',sel.PaymentMethod.value_counts(normalize=True).round(3).to_dict()); print('Internet',sel.InternetService.value_counts(normalize=True).round(3).to_dict())
rows=[]
def add(name,val,**kw):
    t2,s2,r2=ev_run(**kw)
    ov=len(set(s2.customerID)&set(sel.customerID))/max(len(sel),1)
    rows.append((name,val,r2['n_pos'],r2['n'],r2['EV'],r2['ROI'],ov))
for v in [.15,.25]: add('Biên lợi nhuận',v,mar=v)
for v in [.96,.98]: add('Tỷ lệ giữ chân r',v,r=v)
for v in [.005,.015]: add('Lãi suất chiết khấu d',v,d=v)
for v in [.10,.35]: add('Tỷ lệ cứu được s',v,s=v)
for v in [10,35]: add('Chi phí ưu đãi c',v,c=v)
for v in [10000,30000]: add('Ngân sách B',v,B=v)
S=pd.DataFrame(rows,columns=['tham số','giá trị','n_EV>0','n_chọn','EV','ROI','trùng']); print(S.to_string())
S.to_pickle('sens.pkl')
for s_ in np.arange(.05,.16,.01):
    t2,s2,r2=ev_run(s=s_); print(round(s_,2),r2['n_pos'],round(r2['EV']),round(r2['ROI'],2) if r2['n'] else None)
mm=m.sort_values('p_churn',ascending=False).reset_index(drop=True)
mm['dec']=pd.qcut(mm.index,10,labels=False)+1
dec=mm.groupby('dec').agg(n=('y','size'),churn=('y','sum'),rate=('y','mean'),pmean=('p_churn','mean'))
dec['lift']=dec.rate/base; dec['cum_rate']=dec.churn.cumsum()/dec.n.cumsum(); dec['cum_lift']=dec.cum_rate/base; dec['cum_cap']=dec.churn.cumsum()/m.y.sum()
print(dec.round(4)); dec.to_pickle('dec.pkl')
bands=pd.cut(m.p_churn,[-.001,.3,.5,.7,1.0001],labels=['<30%','30–50%','50–70%','≥70%'],right=False)
bd=m.groupby(bands,observed=True).agg(n=('y','size'),churn=('y','sum'),rate=('y','mean'),pm=('p_churn','mean')); print(bd.round(4)); bd.to_pickle('bands.pkl')
cb=pd.cut(m.p_churn,[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.0],include_lowest=True)
cal=m.groupby(cb,observed=True).agg(n=('y','size'),pm=('p_churn','mean'),obs=('y','mean')); print(cal.round(4)); cal.to_pickle('cal.pkl')
for col in ['Contract','tg','InternetService','TechSupport','PaymentMethod','SeniorCitizen']:
    tab=pd.crosstab(m[col],m.y); c2,p,dof,_=chi2_contingency(tab,correction=False); V=np.sqrt(c2/(tab.values.sum()*(min(tab.shape)-1))); print(col,round(c2,2),p,dof,round(V,3))
m['mcg']=pd.cut(m.MonthlyCharges,[0,40,70,100,200]); tab=pd.crosstab(m.mcg,m.y); c2,p,dof,_=chi2_contingency(tab,correction=False); print('MC',p,np.sqrt(c2/(7043*(min(tab.shape)-1))), m.groupby('mcg',observed=True).y.agg(['size','mean']))
def km(g):
    ts=np.sort(g.tenure.unique()); S=1; out={}
    for t_ in ts:
        n_at=(g.tenure>=t_).sum(); d=((g.tenure==t_)&(g.y==1)).sum()
        if n_at>0: S*= (1-d/n_at)
        out[t_]=S
    return pd.Series(out)
K={c:km(g[g.tenure>0]) for c,g in m.groupby('Contract')}
for c,s in K.items(): print(c,[round(s[s.index<=t_].iloc[-1]*100,2) for t_ in (12,24,48)])
pd.to_pickle(K,'km.pkl')

# ===== PHẦN 3: dựng bảng cho báo cáo (data.json) =====
import pandas as pd, numpy as np, json
from scipy.stats import chi2_contingency, chi2 as chi2d, norm
m=pd.read_pickle('m.pkl'); N=len(m); base=m.y.mean()
D={}
def vn(x,d=0):
    s=f"{x:,.{d}f}"; return s.replace(',','§').replace('.',',').replace('§','.')
def pc(x,d=2): return vn(x*100,d)+'%'
D['N']=vn(N); D['churn_n']=vn(int(m.y.sum())); D['churn_pc']=pc(base)
# descriptives
D['desc']=[[c,vn(m[c].count()),vn(m[c].mean(),2),vn(m[c].median(),2),vn(m[c].std(),2),vn(m[c].min(),2),vn(m[c].max(),2)] for c in ['tenure','MonthlyCharges','TotalCharges']]
# frequencies
labels={'gender':'Giới tính','SeniorCitizen':'Người cao tuổi (SeniorCitizen)','Partner':'Có bạn đời','Dependents':'Có người phụ thuộc','PhoneService':'Dịch vụ điện thoại','MultipleLines':'Nhiều đường dây','InternetService':'Dịch vụ Internet','OnlineSecurity':'Bảo mật trực tuyến','OnlineBackup':'Sao lưu trực tuyến','DeviceProtection':'Bảo vệ thiết bị','TechSupport':'Hỗ trợ kỹ thuật','StreamingTV':'Truyền hình trực tuyến','StreamingMovies':'Xem phim trực tuyến','Contract':'Loại hợp đồng','PaperlessBilling':'Hóa đơn điện tử','PaymentMethod':'Phương thức thanh toán'}
fr=[]
for c,l in labels.items():
    g=m.groupby(c).y.agg(['size','sum','mean'])
    for k,r in g.iterrows(): fr.append([l,str(k),vn(r['size']),pc(r['size']/N),vn(r['sum']),pc(r['mean'])])
D['freq']=fr
# churn by tg & contract
tg=m.groupby('tg',observed=True).y.agg(['size','sum','mean']); D['tg']=[[str(k),vn(r['size']),vn(r['sum']),pc(r['mean'])] for k,r in tg.iterrows()]
ct=m.groupby('Contract').y.agg(['size','sum','mean']).reindex(['Month-to-month','One year','Two year']); D['ct']=[[k,vn(r['size']),vn(r['sum']),pc(r['mean'])] for k,r in ct.iterrows()]
cn=pd.crosstab(m.Contract,m.tg).reindex(['Month-to-month','One year','Two year']); cr=pd.crosstab(m.Contract,m.tg,values=m.y,aggfunc='mean').reindex(['Month-to-month','One year','Two year'])
D['pivot']=[[k]+[f"{vn(cn.loc[k,c])} ({pc(cr.loc[k,c],1)})" for c in cn.columns] for k in cn.index]
D['ratio']=vn(ct.loc['Month-to-month','mean']/ct.loc['Two year','mean'],1)
# alt sensitivity
na=m[m.TotalCharges>=0]  # all
raw_missing=m[(m.tenure==0)]
D['no11']=pc(m[m.tenure>0].y.mean(),2); D['n11_churn']=int(raw_missing.y.sum())
a=pd.cut(m.tenure,[-1,6,12,24,48,72],labels=['0–6','7–12','13–24','25–48','49–72']); D['alt5']=[[str(k),vn(r['size']),pc(r['mean'],1)] for k,r in m.groupby(a,observed=True).y.agg(['size','mean']).iterrows()]
b=pd.cut(m.tenure,[-1,12,36,72],labels=['0–12','13–36','37–72']); D['alt3']=[[str(k),vn(r['size']),pc(r['mean'],1)] for k,r in m.groupby(b,observed=True).y.agg(['size','mean']).iterrows()]
# chi-square
g=pd.cut(m.MonthlyCharges,[0,40,70,100,200],right=False)
tests=[('Contract','Contract (H1)',m.Contract),('tenure_group','tenure_group (H2)',m.tg),('MonthlyChargesGroup','MonthlyCharges nhóm (H3)',g),('InternetService','InternetService (H4)',m.InternetService),('TechSupport','TechSupport (H5)',m.TechSupport),('PaymentMethod','PaymentMethod (H6)',m.PaymentMethod),('SeniorCitizen','SeniorCitizen (H7)',m.SeniorCitizen)]
chi=[]
for k,lab,s in tests:
    tab=pd.crosstab(s,m.y); c2,p,dof,_=chi2_contingency(tab,correction=False); V=np.sqrt(c2/(N*(min(tab.shape)-1)))
    e=int(np.floor(np.log10(p))); mant=p/10**e
    chi.append([lab,vn(c2,1),str(dof),f"{vn(mant,2)} × 10^{e}".replace('^-','⁻').replace('^','') if False else f"{vn(mant,2)} × 10{str(e).replace('-','⁻')}".replace('⁻258','⁻²⁵⁸'),vn(V,3)])
D['chi_raw']=chi
# fix superscripts properly
sup=str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
chi2rows=[]
for k,lab,s in tests:
    tab=pd.crosstab(s,m.y); c2,p,dof,_=chi2_contingency(tab,correction=False); V=np.sqrt(c2/(N*(min(tab.shape)-1)))
    e=int(np.floor(np.log10(p))); mant=p/10**e
    chi2rows.append([lab,vn(c2,1),str(dof),f"{vn(mant,2)} × 10{str(e).translate(sup)}",vn(V,3)])
D['chi']=chi2rows
# rates for tests
def rr(s):
    t=m.groupby(s,observed=True).y.mean(); return t
D['rates']={'internet':{k:pc(v) for k,v in rr(m.InternetService).items()},'tech':{k:pc(v) for k,v in rr(m.TechSupport).items()},'pay':{k:pc(v) for k,v in rr(m.PaymentMethod).items()},'sen':{str(k):pc(v) for k,v in rr(m.SeniorCitizen).items()},'mc':[pc(v) for v in rr(g).values]}
# KM + logrank
def km_s(g_,t):
    ts=np.sort(g_.tenure.unique()); S=1.0
    for t_ in ts:
        if t_>t: break
        n_at=(g_.tenure>=t_).sum(); d=((g_.tenure==t_)&(g_.y==1)).sum()
        if n_at>0: S*=1-d/n_at
    return S
def logrank(df,col):
    df=df[df.tenure>0]; groups=sorted(df[col].unique()); K=len(groups)
    times=np.sort(df[df.y==1].tenure.unique()); O=np.zeros(K); E=np.zeros(K); V=np.zeros((K,K))
    for t in times:
        n_k=np.array([(df[df[col]==g_].tenure>=t).sum() for g_ in groups],float); d_k=np.array([((df[df[col]==g_].tenure==t)&(df[df[col]==g_].y==1)).sum() for g_ in groups],float)
        n=n_k.sum(); d=d_k.sum()
        if n<=1: continue
        O+=d_k; E+=d*n_k/n
        V+= (d*(n-d)/(n-1))*(np.diag(n_k/n)-np.outer(n_k,n_k)/n**2)
    diff=(O-E)[:-1]; Vr=V[:-1,:-1]; stat=diff@np.linalg.inv(Vr)@diff; return stat,K-1
km={}
for col,name in [('Contract','Contract'),('InternetService','Internet'),('PaymentMethod','Payment')]:
    st,df_=logrank(m,col); l10=(-st/2/np.log(10)) if df_==2 else chi2d.logsf(st,df_)/np.log(10); e=int(np.floor(l10)); mant=10**(l10-e)
    km[name]={'chi':vn(st,2),'df':df_,'p':f"{vn(mant,2)} × 10{str(e).translate(sup)}"}
    km[name]['S']={str(k):[pc(km_s(g_[g_.tenure>0],t)) for t in (12,24,48)] for k,g_ in m.groupby(col)}
D['km']=km; print(json.dumps(km,ensure_ascii=False,indent=0)[:1500])
# model table (from TV4 report)
D['model']=[['Logistic Regression (mô hình cơ sở)','0,8451','0,6549','2,8657','0,1356','106,47'],['XGBoost','0,8483','0,6639','2,8621','0,1341','106,33']]
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
D['pool']=[vn(roc_auc_score(m.y,m.p_churn),4),vn(average_precision_score(m.y,m.p_churn),4),vn(brier_score_loss(m.y,m.p_churn),4)]
# calibration, decile, bands
cal=pd.read_pickle('cal.pkl'); D['cal']=[[str(k).replace('(-0.001, 0.1]','0–0,1').replace('(','').replace(']','').replace(', ','–').replace('.',','),vn(r['n']),pc(r['pm'],1),pc(r['obs'],1)] for k,r in cal.iterrows()]
dec=pd.read_pickle('dec.pkl'); D['dec']=[[str(k),vn(r['n']),vn(r['churn']),pc(r['rate'],1),vn(r['lift'],2),vn(r['cum_lift'],2),pc(r['cum_cap'],1)] for k,r in dec.iterrows()]
bd=pd.read_pickle('bands.pkl'); D['bands']=[[str(k),vn(r['n']),pc(r['n']/N,1),vn(r['churn']),pc(r['rate'],1),pc(r['pm'],1)] for k,r in bd.iterrows()]
# EV
def ev_run(mar=.20,r=.97,d=.01,s=.25,c=25,B=20000,df=m):
    mm=df.MonthlyCharges*mar; clv=mm*r/(1+d-r); ev=df.p_churn*clv*s-c
    t=df.assign(m_=mm,CLV=clv,EV=ev).sort_values('EV',ascending=False); k=int(B//c); pos=t[t.EV>0]; sel=pos.head(k)
    cost = len(sel) * c
    net_ev = sel.EV.sum()
    roi = net_ev / cost if cost else float('nan')
    return t, sel, dict(n_pos=len(pos), n=len(sel), cost=cost, EV=net_ev, ROI=roi)
t,sel,b0=ev_run()
D['ev']={'npos':vn(b0['n_pos']),'n':vn(b0['n']),'cost':vn(b0['cost']),'EV':vn(b0['EV'],0),'ROI':vn(b0['ROI'],2),'gross':vn((b0['EV']+b0['cost'])/b0['cost'],2),'saved':vn((sel.p_churn*.25).sum(),1),'pmean':pc(sel.p_churn.mean(),1),'pmin':pc(sel.p_churn.min(),1),'mc':vn(sel.MonthlyCharges.mean(),2),'clv':vn(sel.CLV.mean(),2),'act':pc(sel.y.mean(),1),'mtm':pc((sel.Contract=='Month-to-month').mean(),1),'fib':pc((sel.InternetService=='Fiber optic').mean(),1),'ec':pc((sel.PaymentMethod=='Electronic check').mean(),1),'t012':pc((sel.tg=='0–12').mean(),1),'noTech':pc((sel.TechSupport=='No').mean(),1),'sen':pc((sel.SeniorCitizen==1).mean(),1),'nTV':vn(((sel.tg=='0–12')).sum())}
D['sel_tg']=[[str(k),vn(v),pc(v/len(sel),1)] for k,v in sel.tg.value_counts().sort_index().items()]
D['sel_pay']=[[str(k),vn(v),pc(v/len(sel),1)] for k,v in sel.PaymentMethod.value_counts().items()]
D['sel_tech']=[[str(k),vn(v),pc(v/len(sel),1)] for k,v in sel.TechSupport.value_counts().items()]
D['sel_top5']=[[r.customerID,vn(r.MonthlyCharges,2),pc(r.p_churn,1),vn(r.CLV,2),vn(r.EV,2)] for r in sel.head(5).itertuples()]
rows=[]
def add(name,val,**kw):
    t2,s2,r2=ev_run(**kw); ov=len(set(s2.customerID)&set(sel.customerID))/len(sel)
    rows.append([name,val,vn(r2['n_pos']),vn(r2['n']),vn(r2['EV']),vn(r2['ROI'],2),pc(ov,1)])
add('Kịch bản gốc','—')
for v in [.15,.25]: add('Biên lợi nhuận',pc(v,0),mar=v)
for v in [.96,.98]: add('Tỷ lệ giữ chân r',pc(v,0),r=v)
for v in [.005,.015]: add('Lãi suất chiết khấu d',pc(v,1)+'/tháng',d=v)
for v in [.10,.35]: add('Tỷ lệ cứu được s',pc(v,0),s=v)
for v in [10,35]: add('Chi phí ưu đãi c',vn(v)+' USD',c=v)
for v in [10000,30000]: add('Ngân sách B',vn(v)+' USD',B=v)
D['sens']=rows
# break-even s: smallest s where 800th customer EV>0
lo,hi=0.01,0.5
for _ in range(60):
    mid=(lo+hi)/2; _,s2,r2=ev_run(s=mid)
    if r2['n_pos']>=800: hi=mid
    else: lo=mid
D['s_star']=pc(hi,1); print('s*',hi)
for s_ in [.05,.06,.08,.10,.15,.20,.25,.30]:
    _,s2,r2=ev_run(s=s_); print(s_,r2)
D['s_tab']=[[pc(s_,0),vn(ev_run(s=s_)[2]['n_pos']),vn(ev_run(s=s_)[2]['n']),vn(ev_run(s=s_)[2]['EV']),vn(ev_run(s=s_)[2]['ROI'],2)] for s_ in [.06,.08,.10,.15,.20,.25,.30]]
# B scale
D['B_tab']=[[vn(B),vn(ev_run(B=B)[2]['n']),vn(ev_run(B=B)[2]['EV']),vn(ev_run(B=B)[2]['ROI'],2)] for B in [5000,10000,15000,20000,25000,30000]]
# Cong suat hai phia cho phan bo 400/400, voi churn 90 ngay gia dinh.
n_per_arm = 400
control_rate = 0.40
critical_z = norm.ppf(0.975)
power_rows = []
for relative_reduction in (0.125, 0.1875, 0.25, 0.3125):
    treatment_rate = control_rate * (1 - relative_reduction)
    difference = control_rate - treatment_rate
    pooled_rate = (control_rate + treatment_rate) / 2
    null_se = np.sqrt(2 * pooled_rate * (1 - pooled_rate) / n_per_arm)
    alt_se = np.sqrt(
        (control_rate * (1 - control_rate) + treatment_rate * (1 - treatment_rate))
        / n_per_arm
    )
    cutoff = critical_z * null_se
    detection_probability = norm.sf((cutoff - difference) / alt_se) + norm.cdf(
        (-cutoff - difference) / alt_se
    )
    power_rows.append([
        pc(0.50, 0), vn(n_per_arm), vn(n_per_arm), pc(relative_reduction, 2),
        pc(control_rate, 1), pc(treatment_rate, 1), pc(detection_probability, 0),
    ])
D['power'] = power_rows
def _haz(d_):
    e=d_.y.sum(); x=d_[d_.tenure>0].tenure.sum(); return e,x,e/x
D['haz']=[]
for name,d_ in [('Toàn bộ khách',m),('Hợp đồng theo tháng',m[m.Contract=='Month-to-month']),('Theo tháng + Fiber optic',m[(m.Contract=='Month-to-month')&(m.InternetService=='Fiber optic')]),('Theo tháng + Fiber + Electronic check',m[(m.Contract=='Month-to-month')&(m.InternetService=='Fiber optic')&(m.PaymentMethod=='Electronic check')]),('Hợp đồng 1 năm',m[m.Contract=='One year']),('Hợp đồng 2 năm',m[m.Contract=='Two year'])]:
    e,x,h=_haz(d_); D['haz'].append([name,vn(len(d_),0),vn(e,0),vn(x,0),vn(h*100,2)+'%',vn((1-h)*100,2)+'%'])
D['n11_churn']=int(m[m.tenure==0].y.sum())
with open('data.json', 'w', encoding='utf-8') as output:
    json.dump(D, output, ensure_ascii=False, indent=1)
print('sel stats',D['ev']); print(D['sel_tg'],D['sel_pay'],D['sel_tech']); print(D['chi']); print(D['rates']); print(D['no11'],D['alt5'],D['alt3'])

# ===== PHẦN 4: biểu đồ =====
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
NAVY='#1F3864'; RED='#C0392B'; GREY='#8E9AAF'; TEAL='#2E86AB'
m=pd.read_pickle('m.pkl')
def bar(ax,labels,vals,title,color=NAVY,fmt='{:.1f}%',hl=None):
    cols=[RED if (hl is not None and i==hl) else color for i in range(len(vals))]
    b=ax.bar(labels,vals,color=cols,width=.6)
    for r,v in zip(b,vals): ax.text(r.get_x()+r.get_width()/2,v+1,fmt.format(v),ha='center',fontsize=9)
    ax.set_title(title,fontsize=11,loc='left',color=NAVY,fontweight='bold'); ax.set_ylim(0,max(vals)*1.18); ax.set_ylabel('Tỷ lệ rời bỏ (%)')
# fig1 contract + tenure
fig,ax=plt.subplots(1,2,figsize=(9.5,3.6))
c=m.groupby('Contract').y.mean().reindex(['Month-to-month','One year','Two year'])*100
bar(ax[0],['Theo tháng','1 năm','2 năm'],c.values,'Theo loại hợp đồng',hl=0)
t=m.groupby('tg',observed=True).y.mean()*100
bar(ax[1],list(t.index),t.values,'Theo thời gian sử dụng (tháng)',hl=0)
ax[0].axhline(m.y.mean()*100,ls='--',color=GREY,lw=1); ax[1].axhline(m.y.mean()*100,ls='--',color=GREY,lw=1)
ax[0].text(2.45,m.y.mean()*100+1,'TB chung 26,5%',ha='right',fontsize=8,color='#555')
plt.tight_layout(); plt.savefig('f1.png',dpi=200); plt.close()
# fig2: 4 other vars
fig,ax=plt.subplots(2,2,figsize=(9.5,6))
d=m.groupby('InternetService').y.mean().reindex(['DSL','Fiber optic','No'])*100
bar(ax[0,0],['DSL','Fiber optic','Không dùng'],d.values,'Dịch vụ Internet',hl=1)
d=m.groupby('TechSupport').y.mean().reindex(['No','Yes','No internet service'])*100
bar(ax[0,1],['Không có','Có','Không dùng Internet'],d.values,'Hỗ trợ kỹ thuật',hl=0)
d=m.groupby('PaymentMethod').y.mean().reindex(['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'])*100
bar(ax[1,0],['Electronic\ncheck','Mailed\ncheck','Chuyển khoản\ntự động','Thẻ tín dụng\ntự động'],d.values,'Phương thức thanh toán',hl=0)
g=pd.cut(m.MonthlyCharges,[0,40,70,100,200],right=False); d=m.groupby(g,observed=True).y.mean()*100
bar(ax[1,1],['<40','40–<70','70–<100','≥100'],d.values,'Phí hằng tháng (USD)',hl=2)
plt.tight_layout(); plt.savefig('f2.png',dpi=200); plt.close()
# fig3 KM
K=pd.read_pickle('km.pkl'); fig,ax=plt.subplots(figsize=(7,3.8))
for k,lab,col in [('Month-to-month','Theo tháng',RED),('One year','1 năm',TEAL),('Two year','2 năm',NAVY)]:
    s=K[k]; ax.step(s.index,s.values*100,where='post',label=lab,color=col,lw=2)
ax.set_xlabel('Số tháng sử dụng (tenure)'); ax.set_ylabel('Xác suất còn sử dụng (%)'); ax.set_ylim(0,102); ax.legend(frameon=False)
ax.set_title('Đường cong Kaplan–Meier theo loại hợp đồng',loc='left',color=NAVY,fontweight='bold',fontsize=11)
plt.tight_layout(); plt.savefig('f3.png',dpi=200); plt.close()
# fig4 calibration
cal=pd.read_pickle('cal.pkl'); fig,ax=plt.subplots(figsize=(4.6,4.2))
ax.plot([0,1],[0,1],'--',color=GREY,lw=1,label='Hiệu chỉnh hoàn hảo')
ax.plot(cal.pm,cal.obs,'o-',color=NAVY,label='p_churn (ngoài mẫu)')
ax.set_xlabel('Xác suất dự báo trung bình'); ax.set_ylabel('Tỷ lệ rời bỏ quan sát'); ax.legend(frameon=False,fontsize=8)
ax.set_title('Hiệu chỉnh xác suất (tự tính)',loc='left',color=NAVY,fontweight='bold',fontsize=11)
plt.tight_layout(); plt.savefig('f4.png',dpi=200); plt.close()
# fig5 lift curve + decile bars
dec=pd.read_pickle('dec.pkl'); fig,ax=plt.subplots(1,2,figsize=(9.5,3.7))
ax[0].plot(dec.index,dec.cum_lift,'o-',color=NAVY,lw=2); ax[0].axhline(1,ls='--',color=GREY)
for x,y in zip(dec.index,dec.cum_lift): ax[0].text(x,y+.08,f'{y:.2f}',ha='center',fontsize=8)
ax[0].set_xlabel('Decile (1 = rủi ro cao nhất)'); ax[0].set_ylabel('Lift tích lũy'); ax[0].set_xticks(range(1,11))
ax[0].set_title('Đường cong lift',loc='left',color=NAVY,fontweight='bold',fontsize=11)
bar(ax[1],[str(i) for i in dec.index],dec.rate.values*100,'Tỷ lệ rời bỏ thực theo decile',fmt='{:.0f}%',hl=0); ax[1].set_xlabel('Decile')
plt.tight_layout(); plt.savefig('f5.png',dpi=200); plt.close()
# fig6 funnel bands
bd=pd.read_pickle('bands.pkl'); fig,ax=plt.subplots(1,2,figsize=(9.5,3.6))
b=ax[0].barh(list(bd.index)[::-1],bd.n.values[::-1],color=[RED,'#E67E22',TEAL,NAVY][::-1] if False else [NAVY,TEAL,'#E67E22',RED][::-1])
for r,v in zip(b,bd.n.values[::-1]): ax[0].text(v+60,r.get_y()+r.get_height()/2,f'{v:,}'.replace(',','.'),va='center',fontsize=9)
ax[0].set_title('Số khách theo nhóm rủi ro',loc='left',color=NAVY,fontweight='bold',fontsize=11); ax[0].set_xlim(0,5200); ax[0].set_xlabel('Số khách')
bar(ax[1],list(bd.index),bd.rate.values*100,'Tỷ lệ rời bỏ thực theo nhóm',fmt='{:.1f}%',hl=3); ax[1].set_xlabel('Nhóm xác suất dự báo p_churn')
plt.tight_layout(); plt.savefig('f6.png',dpi=200); plt.close()
# fig7 tornado EV
S=pd.read_pickle('sens.pkl'); base=40896.5
names=['Tỷ lệ cứu được s','Tỷ lệ giữ chân r','Biên lợi nhuận','Lãi suất chiết khấu d']
lo=[];hi=[]
for n in names:
    q=S[S['tham số']==n].sort_values('EV'); lo.append(q.EV.iloc[0]); hi.append(q.EV.iloc[1])
fig,ax=plt.subplots(figsize=(8,3.4)); y=np.arange(len(names))
ax.barh(y,[h-base for h in hi],left=base,color=TEAL,height=.5); ax.barh(y,[l-base for l in lo],left=base,color=RED,height=.5)
for i,(l,h) in enumerate(zip(lo,hi)):
    ax.text(l-800,i,f'{l:,.0f}'.replace(',','.'),ha='right',va='center',fontsize=8); ax.text(h+800,i,f'{h:,.0f}'.replace(',','.'),ha='left',va='center',fontsize=8)
ax.axvline(base,color='k',lw=1); ax.set_yticks(y); ax.set_yticklabels(['s: 10%–35%','r: 96%–98%','Biên lợi nhuận: 15%–25%','d: 0,5%–1,5%'])
ax.set_xlabel('Tổng EV (USD); mốc 40.897 là kịch bản gốc'); ax.invert_yaxis(); ax.set_xlim(-5000,78000)
ax.set_title('Độ nhạy của tổng EV với từng giả định (B = 20.000 USD)',loc='left',color=NAVY,fontweight='bold',fontsize=11)
plt.tight_layout(); plt.savefig('f7.png',dpi=200); plt.close()
print('ok')

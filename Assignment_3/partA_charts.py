# Generated from executed notebook; run from the W3_109 folder.


# --- CELL ---
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
ROOT = Path.cwd()
if not (ROOT/'data').exists():
    ROOT = Path(__file__).resolve().parent if '__file__' in globals() else ROOT
sys.path.insert(0, str(ROOT))
from vizlib import PALETTE, lie_factor, simulate_cvd, worst_pair, verdict
OUT = ROOT/'figures'; OUT.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.dpi']=115
print('Data folder:', ROOT/'data')


# --- CELL ---
d=pd.read_csv(ROOT/'data/case01_helmet_rickshaw.csv')
g=d.groupby('helmet_grade')[['trips','head_injuries']].sum();g['rate']=1000*g.head_injuries/g.trips
fig,ax=plt.subplots(figsize=(6,3));ax.bar(g.index,g.rate,color=PALETTE['series'][:2]);ax.set_ylim(bottom=0);ax.set_ylabel('Head injuries / 1,000 trips');ax.set_title('Unadjusted premium injury rate is 2.5× higher');fig.tight_layout();fig.savefig(OUT/'A01_published.png',dpi=180);plt.show();print(g.round(3))
strat=d.groupby(['road_type','helmet_grade'])[['head_injuries','trips']].sum();strat['rate']=1000*strat.head_injuries/strat.trips
print('Rates within road types:\n',strat.round(2));print('Average speeds:',d.groupby('helmet_grade').avg_speed_kph.mean().round(2).to_dict())
fig,ax=plt.subplots(figsize=(8,4));sns.barplot(data=strat.reset_index(),x='road_type',y='rate',hue='helmet_grade',ax=ax,palette=PALETTE['series'][:2]);ax.set_ylabel('Injuries / 1,000 trips');ax.set_xlabel('Road type');ax.set_title('Road mix explains the unadjusted helmet comparison');fig.tight_layout();fig.savefig(OUT/'A01_honest.png',dpi=180);plt.show()


# --- CELL ---
d=pd.read_csv(ROOT/'data/case02_chai_quizzes.csv');x=d.cups_doodh_patti_sold;y=d.quiz_failures;r=x.corr(y)
fig,ax=plt.subplots(figsize=(6,4));ax.scatter(x,y);ax.plot(np.sort(x),np.polyval(np.polyfit(x,y,1),np.sort(x)),color='tab:orange');ax.set(xlabel='Cups sold / month',ylabel='Quiz failures / month',title=f'Monthly chai sales track failure counts (r={r:.2f})');fig.tight_layout();fig.savefig(OUT/'A02_published.png',dpi=180);plt.show()
d['cups_per_student']=d.cups_doodh_patti_sold/d.students_enrolled;d['failures_per_100']=100*d.quiz_failures/d.students_enrolled
fig,ax=plt.subplots(figsize=(6,4));sns.scatterplot(data=d,x='cups_per_student',y='failures_per_100',hue='is_exam_month',style='is_exam_month',ax=ax,palette=PALETTE['series'][:2]);ax.set(xlabel='Cups / enrolled student',ylabel='Failures / 100 enrolled students',title='Normalize the shared student-count denominator');fig.tight_layout();fig.savefig(OUT/'A02_honest.png',dpi=180);plt.show();print('Counts r=',round(r,3),' enrollment r=',d[['students_enrolled','cups_doodh_patti_sold','quiz_failures']].corr().round(3));print('Per-student r=',round(d.cups_per_student.corr(d.failures_per_100),3))


# --- CELL ---
d=pd.read_csv(ROOT/'data/case03_aqi_monitors.csv');d['date']=pd.to_datetime(d.date);d['day']=(d.date-d.date.min()).dt.days+1;by=d.groupby('day').aqi.mean();before=by.loc[:60].mean();after=by.loc[61:].mean()
fig,ax=plt.subplots(figsize=(8,3));ax.plot(by.index,by.values);ax.axvline(61,color='grey',ls='--');ax.hlines(before,1,60,color='tab:red');ax.hlines(after,61,120,color='tab:green');ax.set_ylim(bottom=0);ax.set(xlabel='Day',ylabel='AQI',title=f'Changing-network mean falls {(before-after)/before:.0%}');fig.tight_layout();fig.savefig(OUT/'A03_published.png',dpi=180);plt.show()
count=d.groupby(['station_id',pd.cut(d.day,[0,60,120],labels=['before','after'],include_lowest=True)],observed=True).aqi.count().unstack(fill_value=0);stable=count.index[(count.before>0)&(count.after>0)];q=d[d.station_id.isin(stable)].groupby('day').aqi.mean()
fig,ax=plt.subplots(figsize=(8,3));ax.plot(by.index,by.values,label='All reporting stations',alpha=.6);ax.plot(q.index,q.values,label=f'Same {len(stable)} stations',lw=2);ax.axvline(61,color='grey',ls='--');ax.set(xlabel='Day',ylabel='AQI',title='AQI at consistent stations does not show the claimed drop');ax.legend();fig.tight_layout();fig.savefig(OUT/'A03_honest.png',dpi=180);plt.show();print('Original daily means:',before,after,'stable daily means:',q.loc[:60].mean(),q.loc[61:].mean());print('Stations reporting:',d.groupby(d.day.le(60)).apply(lambda x:x[x.aqi.notna()].station_id.nunique()))


# --- CELL ---
d=pd.read_csv(ROOT/'data/case04_quartet_depts.csv');
def stat_table(data,group,x,y):
 return pd.DataFrame({k:dict(n=len(g),mean_x=g[x].mean(),mean_y=g[y].mean(),sd_x=g[x].std(),sd_y=g[y].std(),r=g[x].corr(g[y]),slope=np.polyfit(g[x],g[y],1)[0]) for k,g in data.groupby(group)}).round(3)
quartet=stat_table(d,'department','study_hours_per_week','final_score_out_of_20')
quartet.loc['rss']=d.groupby('department').apply(lambda g: np.sum((g.final_score_out_of_20-np.polyval(np.polyfit(g.study_hours_per_week,g.final_score_out_of_20,1),g.study_hours_per_week))**2),include_groups=False).round(3).reindex(quartet.columns)
print(quartet.to_string())
print('Case 4 diagnostic: RSS by department is nearly identical:', quartet.loc['rss'].to_dict())
fig,ax=plt.subplots(figsize=(8,2));ax.axis('off');tab=stat_table(d,'department','study_hours_per_week','final_score_out_of_20');ax.table(cellText=tab.values,rowLabels=tab.index,colLabels=tab.columns,loc='center');ax.set_title('Identical summary statistics hide unlike point clouds');fig.tight_layout();fig.savefig(OUT/'A04_published.png',dpi=180);plt.show()
fig,axes=plt.subplots(2,2,figsize=(9,7),sharex=True,sharey=True)
for a,(name,g) in zip(axes.flat,d.groupby('department')):
 a.scatter(g.study_hours_per_week,g.final_score_out_of_20);xx=np.array([g.study_hours_per_week.min(),g.study_hours_per_week.max()]);a.plot(xx,np.polyval(np.polyfit(g.study_hours_per_week,g.final_score_out_of_20,1),xx),color='tab:orange');a.set_title(name)
fig.supxlabel('Study hours per week');fig.supylabel('Final score / 20');fig.suptitle('Same r, markedly different patterns');fig.tight_layout();fig.savefig(OUT/'A04_honest.png',dpi=180);plt.show()


# --- CELL ---
d=pd.read_csv(ROOT/'data/case05_same_stats_shapes.csv');tab=stat_table(d,'shape_name','hours_on_platform','assessment_score')
tab.loc['max_abs_resid']=d.groupby('shape_name').apply(lambda g: np.max(np.abs(g.assessment_score-np.polyval(np.polyfit(g.hours_on_platform,g.assessment_score,1),g.hours_on_platform))),include_groups=False).round(3).reindex(tab.columns)
print(tab.to_string())
print('Case 5 diagnostic: maximum absolute residual by shape:', tab.loc['max_abs_resid'].to_dict())
fig,ax=plt.subplots(figsize=(9,2.5));ax.axis('off');ax.table(cellText=tab.values,rowLabels=tab.index,colLabels=tab.columns,loc='center');ax.set_title('Matching moments do not determine the joint distribution');fig.tight_layout();fig.savefig(OUT/'A05_published.png',dpi=180);plt.show()
fig,axes=plt.subplots(1,5,figsize=(17,3.8),sharex=True,sharey=True)
for a,(k,g) in zip(axes,d.groupby('shape_name')):a.scatter(g.hours_on_platform,g.assessment_score,s=9,alpha=.7);a.set_title(k);a.set_xlabel('Hours')
axes[0].set_ylabel('Assessment score');fig.suptitle('Five different geometries despite matched summary statistics');fig.tight_layout();fig.savefig(OUT/'A05_honest.png',dpi=180);plt.show()


# --- CELL ---
d=pd.read_csv(ROOT/'data/case06_sensor_matrix.csv');cols=[c for c in d.select_dtypes('number') if c not in ['age_band','study_site','hr_device_model']];corr=d[cols].corr()
fig,ax=plt.subplots(figsize=(11,9));sns.heatmap(corr,annot=True,fmt='.1f',cmap='Reds',ax=ax,annot_kws={'size':5});ax.set_title('Naïve: red heatmap conflates signs and derived measures');fig.tight_layout();fig.savefig(OUT/'A06_published.png',dpi=180);plt.show()
print('Matrix shape:',corr.shape,'creatinine/hba1c:',corr.loc['creatinine','hba1c'],'MAP/systolic:',corr.loc['map_mmhg','systolic'])
print('Extremes:',d[['creatinine','hba1c']].describe().to_string());print('Site-level correlations:',d.groupby('study_site').apply(lambda z:z.creatinine.corr(z.hba1c),include_groups=False).round(3).to_dict())
selected=['systolic','diastolic','resting_hr','vo2max','sleep_hours','step_count','hydration_index','cortisol_pm','hba1c','creatinine','age_years'];clean_corr=d[selected].corr();mask=np.triu(np.ones_like(clean_corr,dtype=bool),k=1)
fig,ax=plt.subplots(figsize=(9,7));sns.heatmap(clean_corr,mask=mask,annot=True,fmt='.2f',cmap='RdBu_r',vmin=-1,vmax=1,center=0,square=True,ax=ax,annot_kws={'size':7});ax.set_title('Signed lower-triangle correlations; MAP and probes omitted');fig.tight_layout();fig.savefig(OUT/'A06_honest.png',dpi=180);plt.show()
fig,ax=plt.subplots(figsize=(6,4));sns.scatterplot(data=d,x='creatinine',y='hba1c',hue='study_site',style='study_site',ax=ax);ax.set_title('Check influential biochemical extremes before interpretation');fig.tight_layout();fig.savefig(OUT/'A06_influence.png',dpi=180);plt.show()


# --- CELL ---
d=pd.read_csv(ROOT/'data/case07_dual_axis_series.csv');fig,ax=plt.subplots(figsize=(7,4));ax2=ax.twinx();ax.plot(d.month,d.revenue_pkr_m,color='tab:blue',label='Revenue');ax2.plot(d.month,d.cost_pkr_m,color='tab:red',label='Cost');ax.set_ylim(50,80);ax2.set_ylim(40,56);ax.set_title('Misleading independent scales make costs appear higher');ax.set_ylabel('Revenue (PKR m)');ax2.set_ylabel('Cost (PKR m)');fig.tight_layout();fig.savefig(OUT/'A07_published.png',dpi=180);plt.show()
d['profit']=d.revenue_pkr_m-d.cost_pkr_m
fig,ax=plt.subplots(figsize=(7,4));ax.plot(d.month,d.revenue_pkr_m,marker='o',label='Revenue');ax.plot(d.month,d.cost_pkr_m,marker='s',label='Cost');ax.set_ylim(bottom=0);ax.set_ylabel('PKR million, common scale');ax.legend();ax.set_title('Revenue exceeds costs in all six months');fig.tight_layout();fig.savefig(OUT/'A07_honest.png',dpi=180);plt.show();print(d.to_string(index=False))


# --- CELL ---
d=pd.read_csv(ROOT/'data/vitals_10k.csv');x=d.systolic;fig,axes=plt.subplots(1,3,figsize=(12,3.5))
for a,b in zip(axes,[3,45,400]):a.hist(x,bins=b,color=PALETTE['series'][0]);a.set_title(f'{b} bins; n={len(x):,}');a.set_xlabel('Systolic BP (mmHg)')
axes[0].set_ylabel('Patients');fig.suptitle('Same 10,000 systolic readings, three bin widths');fig.tight_layout();fig.savefig(OUT/'A08_published.png',dpi=180);plt.show()
fig,ax=plt.subplots(figsize=(7,4));edges=np.arange(90,205,5);ax.hist(x,bins=edges,color=PALETTE['series'][0],edgecolor='white');ax.set(xlabel='Systolic BP (mmHg)',ylabel='Patients per 5 mmHg',title='A declared 5-mmHg bin width reveals two pressure groups');fig.tight_layout();fig.savefig(OUT/'A08_honest.png',dpi=180);plt.show();print('n=',len(x),'range=',(x.min(),x.max()),'median=',x.median())


# --- CELL ---
d=pd.read_csv(ROOT/'data/vitals_10k.csv');x=d.spo2;fig,ax=plt.subplots(figsize=(7,4));from scipy.stats import gaussian_kde
xx=np.linspace(80,108,500);ax.plot(xx,gaussian_kde(x)(xx));ax.set_xlim(80,108);ax.axvline(100,color='tab:red',ls='--');ax.set(xlabel='Oxygen saturation (%)',title='Gaussian KDE leaks beyond the physical ceiling');fig.tight_layout();fig.savefig(OUT/'A09_published.png',dpi=180);plt.show()
fig,ax=plt.subplots(figsize=(7,4));values=x.value_counts().sort_index();ax.bar(values.index,values.values,color=PALETTE['series'][0],width=.85);ax.set_xlim(80,101);ax.axvline(100,color='tab:red',ls='--');ax.set(xlabel='Measured SpO2 (%)',ylabel='Patients',title='No recorded saturation exceeds 100%');fig.tight_layout();fig.savefig(OUT/'A09_honest.png',dpi=180);plt.show();print('max=',x.max(),'n above 100=',(x>100).sum())

"""Build tables, standalone plots, HTML report and an executed results notebook."""
import argparse
import base64
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, average_precision_score

LABELS = {'pooled_poisson':'Pooled Poisson','recent_poisson':'Last 30d Poisson',
          'ewma_poisson':'EWMA Poisson','seasonal_poisson':'Weekly Poisson','shrinkage_nb':'Shrunk NB',
          'boosted_poisson':'Boosted Poisson','direct_churn':'Boosted churn',
          'colleague_constant':'Reference constant','colleague_logistic':'Reference logistic',
          'colleague_bce':'Reference MLP BCE','colleague_nb':'Reference MLP NB',
          'colleague_zinb':'Reference MLP ZINB','gru_poisson':'Personal GRU Poisson',
          'gru_nb':'Personal GRU NB','gru_shared_nb':'Shared GRU NB'}


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--results',default='results/gender_v1')
    parser.add_argument('--bootstrap',type=int,default=500)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    run=root/args.results
    figures=run/'figures'; figures.mkdir(exist_ok=True)
    frames=[pd.read_csv(p) for p in sorted((run/'metrics').glob('*.csv'))]
    metrics=pd.concat(frames,ignore_index=True)
    metrics.to_csv(run/'metrics_all.csv',index=False)
    pooled=metrics[metrics.tau.astype(str)=='pooled']
    values=['AP','ROC_AUC','Brier','NLL_count','MAE_count','RMSE_count','coverage_90','width_90','fit_predict_seconds']
    grouped=pooled.groupby('model')[values].agg(['mean','std'])
    grouped.columns=['_'.join(c) for c in grouped.columns]
    grouped['runs']=pooled.groupby('model').size()
    grouped=grouped.sort_values('AP_mean',ascending=False)
    grouped.to_csv(run/'summary.csv')
    shown=pd.DataFrame(index=grouped.index)
    for metric in values:
        def format_value(row):
            mean,std=row[f'{metric}_mean'],row[f'{metric}_std']
            if pd.isna(mean): return '—'
            return f'{mean:.4f} ± {std:.4f}' if row.runs>1 else f'{mean:.4f}'
        shown[metric]=grouped.apply(format_value,axis=1)
    shown['runs']=grouped.runs
    shown.to_csv(run/'summary_formatted.csv')
    plt.rcParams.update({'figure.dpi':130,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    images=[]
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figures/f'{name}.png',bbox_inches='tight')
        fig.savefig(figures/f'{name}.svg',bbox_inches='tight')
        plt.close(fig); images.append(name)
    fig,axes=plt.subplots(1,3,figsize=(17,7))
    for ax,metric,title in zip(axes,['AP','Brier','NLL_count'],['AP (higher is better)','Brier (lower is better)','Count NLL (lower is better)']):
        table=grouped.dropna(subset=[f'{metric}_mean']).sort_values(f'{metric}_mean')
        colors=['#24846b' if not k.startswith('colleague') else '#798ca8' for k in table.index]
        ax.barh([LABELS[k] for k in table.index],table[f'{metric}_mean'],
                xerr=table[f'{metric}_std'].fillna(0),color=colors,capsize=3)
        ax.set_title(title); ax.grid(axis='x',alpha=.2)
    save(fig,'01_model_comparison')
    names=[k for k in ['direct_churn','ewma_poisson','gru_poisson','gru_nb','gru_shared_nb','colleague_bce','colleague_zinb']
           if (run/'predictions'/f'{k}_42_val.csv').exists()]
    predictions={k:pd.read_csv(run/'predictions'/f'{k}_42_val.csv',dtype={'customer_id':str}) for k in names}
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for name,df in predictions.items():
        y=df.actual.eq(0)
        precision,recall,_=precision_recall_curve(y,df.p_zero)
        axes[0].plot(recall,precision,label=LABELS[name])
        fraction,probability=calibration_curve(y,df.p_zero,n_bins=10,strategy='quantile')
        axes[1].plot(probability,fraction,'.-',label=LABELS[name])
    axes[0].axhline(.11549084596,ls='--',color='gray',label='Inactivity share')
    axes[0].set(xlabel='Recall',ylabel='Precision',title='Precision–recall, seed 42')
    axes[1].plot([0,1],[0,1],'k--',alpha=.5)
    axes[1].set(xlabel='Predicted P(N=0)',ylabel='Observed zero share',title='Calibration, seed 42')
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,'02_pr_calibration')
    training=[]
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for p in sorted((run/'training').glob('*.csv')):
        if not p.stem.endswith('_42'): continue
        df=pd.read_csv(p); name=p.stem[:-3]
        axes[0].plot(df.epoch,df.validation_nll,'.-',label=LABELS[name])
        axes[1].plot(df.epoch,df.validation_ap,'.-',label=LABELS[name])
        training.append(df.assign(model=name))
    for ax,title,ylabel in zip(axes,['Validation count NLL','Validation inactivity AP'],['NLL','AP']):
        ax.set(title=title,xlabel='Epoch',ylabel=ylabel); ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,'03_training')
    if training: pd.concat(training).to_csv(run/'learning_curves_seed42.csv',index=False)
    aggregate=[]
    for p in sorted((run/'predictions').glob('*_42_val.csv')):
        df=pd.read_csv(p)
        if 'mean' not in df: continue
        name=p.name[:-len('_42_val.csv')]
        table=df.groupby('tau')[['actual','mean']].sum().reset_index()
        aggregate.append(table.assign(model=name,absolute_error=abs(table.actual-table['mean'])))
    aggregate=pd.concat(aggregate,ignore_index=True)
    aggregate.to_csv(run/'aggregate_seed42.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5))
    for name,df in aggregate.groupby('model'):
        if name not in ['gru_nb','gru_shared_nb','colleague_nb','colleague_zinb','ewma_poisson','boosted_poisson']:continue
        ax.plot(df.tau,df['mean'],'.-',label=LABELS[name])
    actual=aggregate.groupby('tau').actual.first()
    ax.plot(actual.index,actual,'k.-',lw=2,label='Observed')
    ax.set(xlabel='Snapshot day tau',ylabel='Total purchases over next 30 days',title='Eligible cohort total, seed 42')
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,'04_aggregate')
    # Fixed activity slices; client IDs join only, never input to models.
    x=pd.read_csv(root/'data/v1/val.csv',dtype={'customer_id':str})
    subgroup=[]
    for name,df in predictions.items():
        joined=df.merge(x[['customer_id','tau','c90']],on=['customer_id','tau'],validate='one_to_one')
        joined['activity']=pd.cut(joined.c90,[0,3,15,60,np.inf],labels=['1–3','4–15','16–60','61+'])
        for activity,g in joined.groupby('activity',observed=True):
            row=dict(model=name,activity=activity,samples=len(g),zero_share=g.actual.eq(0).mean(),
                     AP=average_precision_score(g.actual.eq(0),g.p_zero))
            if 'nll' in g: row['NLL_count']=g.nll.mean()
            subgroup.append(row)
    pd.DataFrame(subgroup).to_csv(run/'activity_slices_seed42.csv',index=False)
    sub=pd.DataFrame(subgroup)
    fig,ax=plt.subplots(figsize=(10,4))
    for name,g in sub.groupby('model'):
        ax.plot(g.activity,g.AP,'.-',label=LABELS[name])
    ax.set(xlabel='Purchases in historical 90 days',ylabel='AP',title='Activity slices, seed 42 (different class prevalence)')
    ax.legend(fontsize=8,bbox_to_anchor=(1,1)); ax.grid(alpha=.2)
    save(fig,'05_activity_slices')
    # Paired client-cluster bootstrap preserves dependence between snapshots.
    bootstrap=[]
    for first,second in [('gru_nb','colleague_zinb'),('gru_shared_nb','gru_nb'),('direct_churn','colleague_bce')]:
        if first not in predictions or second not in predictions:continue
        a,b=predictions[first],predictions[second]
        b=a[['customer_id','tau']].merge(b,on=['customer_id','tau'],validate='one_to_one')
        codes,clients=pd.factorize(a.customer_id)
        rng=np.random.default_rng(42); ap_diff=[]; nll_diff=[]
        for _ in range(args.bootstrap):
            frequencies=np.bincount(rng.integers(0,len(clients),len(clients)),minlength=len(clients))
            weights=frequencies[codes]
            ap_diff.append(average_precision_score(a.actual.eq(0),a.p_zero,sample_weight=weights)-
                           average_precision_score(b.actual.eq(0),b.p_zero,sample_weight=weights))
            if 'nll' in a and 'nll' in b:
                nll_diff.append(np.average(a.nll-b.nll,weights=weights))
        for metric,values_,point in [('AP',ap_diff,average_precision_score(a.actual.eq(0),a.p_zero)-average_precision_score(b.actual.eq(0),b.p_zero)),
                                      ('NLL_count',nll_diff,a.nll.mean()-b.nll.mean() if nll_diff else np.nan)]:
            if values_:
                lo,hi=np.quantile(values_,[.025,.975])
                bootstrap.append(dict(first=first,second=second,metric=metric,difference=point,
                                      lower_95=lo,upper_95=hi,replicates=args.bootstrap,seed=42))
    boot=pd.DataFrame(bootstrap);boot.to_csv(run/'paired_client_bootstrap.csv',index=False)
    # Validate reference seed42 reproduces the teammate README figures.
    reference=pooled.set_index(['model','seed'])
    assert abs(reference.loc[('colleague_logistic',42),'AP']-.49230)<1e-5
    assert abs(reference.loc[('colleague_zinb',42),'NLL_count']-3.20949)<1e-5
    best_ap=grouped.AP_mean.idxmax()
    best_nll=grouped.NLL_count_mean.idxmin()
    gru=grouped.loc['gru_nb']
    shared=grouped.loc['gru_shared_nb']
    conclusion=(f"Лучший средний AP: {LABELS[best_ap]} — {grouped.loc[best_ap,'AP_mean']:.4f}. "
                f"Лучший средний NLL: {LABELS[best_nll]} — {grouped.loc[best_nll,'NLL_count_mean']:.4f}. "
                f"Персональная GRU NB: AP {gru.AP_mean:.4f}, NLL {gru.NLL_count_mean:.4f}; "
                f"GRU с общим контекстом: AP {shared.AP_mean:.4f}, NLL {shared.NLL_count_mean:.4f}.")
    notes=("Gender v1, train 83 567 снимков, validation 25 344 снимка (tau 307 и 337), "
           "доля нулей 11,549%. Все модели обучены только на train, тест не оценивался. "
           "Нейросетевые модели: seed 42, 43, 44; ± — стандартное отклонение по seed, "
           "не доверительный интервал. Детерминированные методы запущены один раз. "
           "Чекпойнт каждой GRU выбран по минимальному NLL на validation из максимум 20 эпох, "
           "поэтому оценки на этой validation имеют оптимизм выбора и требуют будущего test. "
           "У остальных моделей фиксированные настройки. Общая GRU использует расширенные входы: "
           "историю активности других подходящих клиентов и 7-дневную фазу. Поэтому это не сравнение "
           "при одинаковом объёме информации; дополнительные параметры и календарь тоже могут влиять. "
           "Все расчёты на CPU. Версии пакетов отличаются от requirements коллеги; опубликованные "
           "метрики seed 42 воспроизведены. Отдельная метка окончательного ухода в Gender отсутствует.")
    arch=("GRU: один слой, hidden_size=16; вход log(1+counts), история 90 дней. "
          "Среднее = (c90/3) × exp(поправка GRU), NB-head оценивает индивидуальный k. "
          "Adam lr=0.003, batch=512, weight decay=1e-4, clip=5; early stopping patience=5. "
          "Веса обученных GRU сохранены в models/*.pt; проверена точность восстановления прогнозов. "
          "У коллеги изначально были исходники и опубликованные метрики, не сохранённые веса. "
          "Его модели переобучены здесь; CSV их прогнозов сохранены, веса его MLP не экспортируются исходным API.")
    def mdtable(df):
        columns=['model']+list(df.columns)
        rows=[columns,['---']*len(columns)]
        rows += [[str(idx)]+[str(v) for v in row] for idx,row in df.iterrows()]
        return '\n'.join('| '+' | '.join(row)+' |' for row in rows)
    text='# Gender v1: результаты на validation\n\n'+conclusion+'\n\n'+notes+'\n\n'+arch+'\n\n'+mdtable(shown)+'\n\n'
    text+='## Парный bootstrap по клиентам (seed 42)\n\nРазность first − second: для AP выше лучше, для NLL ниже лучше. 95% интервалы условны на обученной модели и выбранной validation.\n\n'+mdtable(boot.set_index(['first','second','metric']))+'\n'
    for name in images:text+=f'\n![{name}](figures/{name}.png)\n'
    (run/'REPORT.md').write_text(text,encoding='utf-8')
    blocks=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Gender: результаты</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 20px;color:#182632}p{line-height:1.6}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}h1,h2{color:#245f58}</style>',
            '<h1>Gender v1: результаты на validation</h1>',f'<p>{html.escape(conclusion)}</p>',
            f'<p>{html.escape(notes)}</p>',f'<p>{html.escape(arch)}</p>',shown.to_html(escape=True),
            '<h2>Парные различия: bootstrap по клиентам</h2>',boot.to_html(index=False)]
    for name in images:
        encoded=base64.b64encode((figures/f'{name}.png').read_bytes()).decode()
        blocks.append(f'<img alt="{name}" src="data:image/png;base64,{encoded}">')
    blocks.append('</html>');(run/'report.html').write_text('\n'.join(blocks),encoding='utf-8')
    # Notebook contains outputs immediately; rerunning uses the saved experiment artifacts.
    import nbformat as nbf
    nb=nbf.v4.new_notebook()
    nb.cells=[nbf.v4.new_markdown_cell('# Gender v1: фактические результаты\n\n'+conclusion+'\n\n'+notes),
              nbf.v4.new_markdown_cell(arch)]
    table=nbf.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT = Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nRUN = ROOT/'results/gender_v1'\nsummary = pd.read_csv(RUN/'summary_formatted.csv', index_col=0)\ndisplay(summary)")
    table.execution_count=1
    table.outputs=[nbf.v4.new_output('display_data',data={'text/html':shown.to_html(),'text/plain':shown.to_string()})]
    nb.cells.append(table)
    for i,name in enumerate(images,2):
        cell=nbf.v4.new_code_cell(f"display(Image(filename=str(RUN/'figures/{name}.png')))")
        cell.execution_count=i
        cell.outputs=[nbf.v4.new_output('display_data',data={'image/png':base64.b64encode((figures/f'{name}.png').read_bytes()).decode(),'text/plain':name})]
        nb.cells.append(cell)
    cell=nbf.v4.new_code_cell("display(pd.read_csv(RUN/'paired_client_bootstrap.csv'))")
    cell.execution_count=len(images)+2
    cell.outputs=[nbf.v4.new_output('display_data',data={'text/html':boot.to_html(index=False),'text/plain':boot.to_string(index=False)})]
    nb.cells.append(cell)
    nb.cells.append(nbf.v4.new_markdown_cell('Validation используется для выбора чекпойнта. Test остаётся для следующего согласованного запуска. CSV, конфигурации, логи обучения и веса лежат в `results/gender_v1/`.'))
    nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
    nbf.write(nb,root/'notebooks/gender_v1_results.ipynb')
    print(conclusion)
    print(shown.to_string())
    print(boot.to_string(index=False))


if __name__=='__main__':
    main()

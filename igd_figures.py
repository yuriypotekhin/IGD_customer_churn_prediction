"""Render a compact, shareable Russian benchmark report from aggregate JSON only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from igd_report import DOC, summary

INK = "#162E43"
TEAL = "#006D65"
MUTED = "#456075"
PALE = "#E8F4F2"
GREY = "#ECF1F5"
ORANGE = "#B6471A"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"font.size":10,
                     "pdf.fonttype":42,"axes.spines.right":False,"axes.spines.top":False})


def number(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}".replace(".",",")


def text(fig,x,y,s,size=10,color=INK,bold=False,anchor="left"):
    fig.text(x,y,s,ha=anchor,va="center",size=size,color=color,
             weight="bold" if bold else "normal")


def band(fig,x,y,w,h,color):
    fig.add_artist(plt.Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=color,
                                 edgecolor="none",zorder=-1))


def page(num, title, caption):
    fig = plt.figure(figsize=(8.27,11.69),facecolor="white")
    band(fig,.065,.947,.05,.006,TEAL)
    text(fig,.13,.95,"GENDER V1     /     ВРЕМЕННЫЕ РЯДЫ",9,TEAL,True)
    text(fig,.935,.95,f"IGD     /     0{num}",9,MUTED,True,"right")
    text(fig,.065,.897,title,20,INK,True)
    text(fig,.065,.86,caption,10,MUTED)
    band(fig,.065,.065,.87,.001,GREY)
    text(fig,.065,.042,"Gender v1    •    Горизонт 30 дней    •    Оценка по времени    •    31 метод",8.5,MUTED)
    return fig


def results(test,val):
    ap = summary(test,"AP")
    dist = summary(test,"NLL_count")
    vap = summary(val,"AP")
    fig = page(1,"Пауза в покупках на 30 дней",
               "Тест на датах 367, 397 и 427. Всего 38 954 снимка, из них 4 364 без покупок.")
    d = ap["D7"]
    for i,(tag,value,foot) in enumerate([
        ("AP  ·  IGD с HT",number(d["AP"]),"выше лучше"),
        ("ТОП-10%  ·  ТОЧНОСТЬ",number(100*d["precision10"],1)+"%","доля пауз в группе риска"),
        ("ТОП-10%  ·  ПОЛНОТА",number(100*d["recall10"],1)+"%","доля найденных пауз")]):
        x = .065+.295*i
        band(fig,x,.734,.28,.09,PALE if i==0 else GREY)
        text(fig,x+.014,.804,tag,8.5,TEAL,True)
        text(fig,x+.014,.773,value,17,INK,True)
        text(fig,x+.014,.749,foot,8,MUTED)
    text(fig,.065,.697,"Как модели ранжируют клиентов",13,INK,True)
    cols = [.08,.55,.673,.799,.92]
    for j,c in enumerate(["Метод","AP val","AP test","AUC test","Brier test"]):
        text(fig,cols[j],.661,c,9,MUTED,True,"right" if j else "left")
    models = [("D7","IGD с HT"),("D7flat","Без фона"),("D7off","Без энкодера"),
              ("D7c","Обычный Transformer"),("D7bce","HT + классификация (BCE)"),
              ("D4s","IGD с GRU и сезонностью"),("D1","GRU с ZINB"),("zinb","MLP с ZINB"),
              ("bce","MLP с BCE"),("catboost","CatBoost"),("constant","Доля пауз на train")]
    for i,(m,desc) in enumerate(models):
        y = .633-.025*i
        if i%2==0:
            band(fig,.065,y-.011,.87,.023,PALE if i==0 else "#F4F7FA")
        for j,c in enumerate([desc,number(vap[m]["AP"]),number(ap[m]["AP"]),
                              number(ap[m]["ROC_AUC"]),number(ap[m]["Brier"])]):
            text(fig,cols[j],y,c,9.3,TEAL if i==0 else INK,i==0,"right" if j else "left")
    text(fig,.065,.345,"Насколько точно предсказано число покупок",13,INK,True)
    for j,c in enumerate(["Метод","NLL","MAE","RMSE","Покрытие"]):
        text(fig,cols[j],.313,c,9,MUTED,True,"right" if j else "left")
    for i,(m,desc) in enumerate([models[j] for j in (0,1,3,5,6,7)]):
        y = .285-.024*i
        if i%2==0:
            band(fig,.065,y-.011,.87,.022,PALE if i==0 else "#F4F7FA")
        row = dist[m]
        for j,c in enumerate([desc,number(row["NLL_count"]),number(row["MAE_count"],2),
                              number(row["RMSE_count"],2),number(100*row["coverage90"],1)+"%"]):
            text(fig,cols[j],y,c,9.3,TEAL if i==0 else INK,i==0,"right" if j else "left")
    text(fig,.065,.127,"Сверху веса выбраны по AP, снизу по NLL на валидации. Усреднены три запуска нейросетей.",8.7,MUTED)
    text(fig,.065,.106,"AP и AUC лучше при росте. Brier, NLL и ошибки лучше при снижении. Покрытие дано для",8.7,MUTED)
    text(fig,.065,.087,"интервала от 5-го до 95-го процентиля. Пауза не доказывает окончательный уход клиента.",8.7,MUTED)
    return fig


def effects(ax,intervals):
    labels = [("D7off","Без энкодера"),("D7c","Обычный Transformer"),
              ("D7flat","Без фона"),("D7bce","HT + классификация (BCE)"),
              ("bce","Табличный BCE"),("zinb","Табличный ZINB")]
    data = {x["second"]:x for x in intervals if x["metric"]=="AP" and x["first"]=="D7"}
    ax.axvline(0,color=MUTED,lw=1,ls="--")
    for i,(m,_) in enumerate(labels):
        r=data[m]
        color = TEAL if r["low"]>0 else ORANGE if r["high"]<0 else MUTED
        ax.plot([r["low"],r["high"]],[i,i],color=color,lw=2.7,solid_capstyle="round")
        ax.scatter([r["delta"]],[i],s=63,color=color,edgecolor="white",zorder=3)
        ax.text(1.03,i,number(r["delta"]),transform=ax.get_yaxis_transform(),
                ha="left",va="center",weight="bold",size=9,color=color)
    ax.set_yticks(range(len(labels)),[c for _,c in labels])
    ax.set_ylim(len(labels)-.45,-.55)
    ax.set_xlim(min(0,min(data[m]["low"] for m,_ in labels))-.002,
                max(0,max(data[m]["high"] for m,_ in labels))+.002)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:number(x,3)))
    ax.tick_params(axis="both",length=0,labelsize=9,colors=INK,pad=8)
    ax.grid(axis="x",color=GREY,zorder=-2)
    ax.set_axisbelow(True)
    for edge in ax.spines.values():
        edge.set_visible(False)


def analysis_page(test, intervals):
    fig = page(2,"Что даёт каждый блок IGD",
               "Разность AP на тесте равна AP модели D7 минус AP указанной модели.")
    text(fig,.065,.809,"Справа от нуля лучше D7, слева лучше модель сравнения",12,INK,True)
    ax = fig.add_axes([.32,.545,.51,.245])
    effects(ax,intervals)
    text(fig,.065,.49,"Точки показывают среднюю разность. Линии дают 95%-е интервалы по 1 000 парных",9,MUTED)
    text(fig,.065,.472,"выборок клиентов. При пересечении нуля уверенно определить знак эффекта нельзя.",9,MUTED)
    text(fig,.065,.454,"Интервалы учитывают повторные снимки клиента. Новые календарные периоды не моделируются.",9,MUTED)
    text(fig,.065,.407,"Как менялся результат по месяцам",13,INK,True)
    cols = [.075,.31,.50,.70,.918]
    for i,t in enumerate(["День τ","AP D7","AP без фона","Покупки","Прогноз D7"]):
        text(fig,cols[i],.373,t,9,MUTED,True,"right" if i else "left")
    for i,date in enumerate(("367","397","427")):
        a = summary(test,"AP",date)
        n = summary(test,"NLL_count",date)["D7"]
        y = .34-i*.03
        band(fig,.065,y-.013,.87,.026,PALE if i%2==0 else "#F4F7FA")
        for j,c in enumerate([date,number(a["D7"]["AP"]),number(a["D7flat"]["AP"]),
                              f'{n["actual_total"]:,.0f}'.replace(","," "),
                              f'{n["expected_total"]:,.0f}'.replace(","," ")]):
            text(fig,cols[j],y,c,10,INK,False,"right" if j else "left")
    text(fig,.065,.235,"Что именно обучалось",13,INK,True)
    for i,s in enumerate([
        "Энкодер HT сжимает последние 256 покупок до даты прогноза. Учитываются время, MCC",
        "и сумма. Это компактная реализация с предобучением на следующей покупке. Веса энкодера",
        "заморожены. Голова объединяет историю с четырьмя оценками личной интенсивности.",
        "Общий фон оценивается по прошлым покупкам и экстраполируется на следующие 30 дней.",
        "ZINB выдаёт распределение числа покупок. Риск паузы равен полной вероятности нуля.",
        "В суммы включены клиенты с покупками за прошлые 90 дней. Новые клиенты не учитываются."]):
        text(fig,.065,.202-i*.020,s,9.2,INK)
    return fig


def main():
    test,val = [json.loads((DOC/f"{s}.json").read_text()) for s in ("test","val")]
    with PdfPages(DOC/"IGD_Gender_RU.pdf",metadata={"Title":"IGD на Gender v1"}) as pdf:
        for fig in (results(test["runs"],val["runs"]),analysis_page(test["runs"],test["intervals"])):
            pdf.savefig(fig)
            plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,4))
    fig.subplots_adjust(left=.30,right=.86,bottom=.15,top=.81)
    effects(ax,test["intervals"])
    text(fig,.035,.919,"Разность AP на тесте между D7 и указанной моделью",14,INK,True)
    text(fig,.035,.849,"Парный бутстреп клиентов  ·  95%-й интервал  ·  положительная разность в пользу D7",10,MUTED)
    fig.savefig(DOC/"effects.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()

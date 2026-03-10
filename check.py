import time
from ib_insync import IB, Stock
import asyncio
ib = IB()
ib.connect('127.0.0.1', 7496, clientId=123)

ib.reqMarketDataType(1)


SYM = 'TSLA'
USE_RTH = False
last_update = {'t': None}

contract = Stock(SYM, 'SMART', 'USD', primaryExchange='NASDAQ')
ib.qualifyContracts(contract)

# ticker = ib.reqMktData(contract, '', False, False)
# ib.sleep(2)
# print('live last', ticker.last, 'bid', ticker.bid, 'ask', ticker.ask)

bars = ib.reqHistoricalData(
    contract,
    endDateTime='',
    durationStr='1 D',
    barSizeSetting='1 min',
    whatToShow='TRADES',
    useRTH=USE_RTH,
    formatDate=1,
    keepUpToDate=True
)
print(bars)
def on_update(barlist, hasNewBar):
    last = barlist[-1]
    last_update['t'] = time.time()
    print('>>> [BarDataList.updateEvent]', hasNewBar, len(barlist), last.close, last.date)

bars.updateEvent += on_update

async def watchdog():
    # 每 10 秒检查一次是否“卡住”（30 秒无新bar）
    while True:
        if last_update['t'] is not None:
            gap = time.time() - last_update['t']
            if gap > 30:
                print(f'!!! 警告：{int(gap)}s 没有新bar，可能是权限/时段/网络问题')
        await asyncio.sleep(10)

# 同时跑 watchdog（或你其它的定时任务）
ib.run()

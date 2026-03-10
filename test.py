#!/usr/bin/env python3
"""
connect_test.py - 简单验证能否成功连接 IBKR (TWS / IB Gateway)

读取 config.yaml 的 broker 配置，
尝试连接，打印版本号、账户号、当前服务器时间。
"""

from ib_insync import IB
import yaml

def main():
    # 读取配置
    with open('/home/weiming/Project/ibkr_stock_system/config.yaml', 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    broker_cfg = cfg.get('broker', {})
    host = broker_cfg.get('host', '127.0.0.1')
    port = broker_cfg.get('port', 7497)
    client_id = broker_cfg.get('client_id', 101)
    print(f"🔌 Connecting to IBKR at {host}:{port} (client_id={client_id}) ...")

    ib = IB()
    try:
        ib.connect(host, port, clientId=client_id, timeout=10)
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        print("⚠️ 请确认 TWS/IB Gateway 已登录并开启 API (File→Global Configuration→API→Settings)。")
        return

    # 成功后打印关键信息
    print("✅ Connected!")
    print(f"Server Version: {ib.client.serverVersion()}")
    print(f"TWS Time: {ib.reqCurrentTime()}")
    accs = ib.managedAccounts()
    print(f"Accounts: {accs if accs else '(none)'}")

    # 断开连接
    ib.disconnect()
    print("🔚 Disconnected cleanly.")

if __name__ == '__main__':
    main()

"""إعدادات كل سوق. التكلفة (عمولة + انزلاق) تُعدّل من strategy.COST_BPS."""
MARKETS = {
    "SA": {"ttl_days": 7, "stop_atr_daily": 1.0, "rr": 2.0, "min_rvol": 1.2, "max_hold_bars": 50},   # حوالي 10 جلسات
    "US": {"ttl_days": 7, "stop_atr_daily": 1.0, "rr": 2.0, "min_rvol": 1.2, "max_hold_bars": 70},   # حوالي 10 جلسات
    # العملات تُضاف لاحقاً بعد تحديد المنصة ومصدر البيانات والعمولة
}

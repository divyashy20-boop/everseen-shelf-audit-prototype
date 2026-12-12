"""Deterministic POS/stock-assisted task ranking. Inputs may be simulated.

Revenue/margin at risk are estimates from observed velocity, not realised loss.
This module suggests cause checks; it cannot establish theft from a stock gap.
"""
import math

def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid {name}')
    return value

def rank_tasks(tasks, sku_records, now, max_data_age=300, synthetic=False):
    _nonnegative(now, 'wall clock')
    ranked=[]
    for task in tasks:
        row=dict(task)
        record=sku_records.get(task.get('sku'), {})
        absent_since=task.get('absence_since_utc', now)
        _nonnegative(absent_since, 'absence start')
        if absent_since > now: raise ValueError('Absence starts in the future')
        hours=(now-absent_since)/3600
        stamp=record.get('observed_at')
        fresh=stamp is not None and isinstance(stamp,(int,float)) and not isinstance(stamp,bool) and math.isfinite(stamp) and 0 <= now-stamp <= max_data_age
        row.update(data_status='fresh' if fresh else 'missing_or_stale', synthetic_inputs=synthetic,
                   empty_minutes=hours*60, revenue_at_risk_rupees=None, margin_at_risk_rupees=None,
                   urgency_score=None, cause_checks=['Confirm stock data and scan the bin'],
                   cause_status='hypothesis_only', operational_alert=False)
        if fresh:
            velocity=_nonnegative(record['units_per_hour'], 'POS velocity')
            price=_nonnegative(record['unit_price_rupees'], 'unit price')
            margin=_nonnegative(record['unit_margin_rupees'], 'unit margin')
            if margin > price: raise ValueError('Unit margin exceeds price')
            is_shortage=task['kind'] in ('SHELF_STOCKOUT','LOW_FACINGS')
            row.update(revenue_at_risk_rupees=round(velocity*hours*price,2) if is_shortage else 0,
                       margin_at_risk_rupees=round(velocity*hours*margin,2) if is_shortage else 0,
                       urgency_score=round(velocity*hours*margin,2) if is_shortage else 0,
                       ranking_method='units/hour × hours absent × rupees margin/unit',
                       cause_checks=[])
            if record.get('visible_elsewhere',0)>0:
                row['cause_checks'].append('Possible misplacement: check the named nearby bin')
            if record.get('backroom_units',0)>0:
                row['cause_checks'].append('Possible replenishment gap: bring stock from backroom')
            if record.get('on_hand',0)>0 and not record.get('backroom_units',0) and not record.get('visible_elsewhere',0):
                row['cause_checks'].append('Possible phantom stock: reconcile receipts, POS sales and physical count')
                if all(k in record for k in ('opening_units','received_units','sold_units')):
                    residual=record['opening_units']+record['received_units']-record['sold_units']
                    row['book_expected_units']=residual
                    row['cause_checks'].append('Unexplained missing units: check damage, counting error or shrink; theft is not established')
            if not row['cause_checks']:
                row['cause_checks']=['Possible true stockout: check supplier/reorder status']
        ranked.append(row)
    # Fresh estimated business impact first. Fallback tasks remain visible.
    return sorted(ranked, key=lambda r:(r['urgency_score'] is None,
                                        -(r['urgency_score'] or 0),-r.get('priority',0),
                                        r.get('zone',''),r.get('sku') or ''))

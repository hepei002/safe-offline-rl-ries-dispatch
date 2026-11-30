"""Explicit endpoint inventory valuation; not a physical recharge guarantee."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.policies.common import initial_storage


@dataclass(frozen=True)
class InventoryValues:
    battery_eur_per_mwh: float
    heat_eur_per_mwh_th: float
    reference_cop: float = 3.0


def inventory_values(system: dict, cost: dict, reference_cop: float = 3.0) -> InventoryValues:
    """Fixed base tariff / nominal recharge conversion, independent of test data."""
    price=float(cost['costs']['electricity_import_eur_per_mwh']['base'])
    if reference_cop<=0:raise ValueError('reference COP must be positive')
    return InventoryValues(price/float(system['battery']['charge_efficiency']),
        price/(reference_cop*float(system['thermal_storage']['charge_efficiency'])),reference_cop)


def endpoint_settlement(initial_battery,initial_heat,final_battery,final_heat,values,scale=1.):
    return float(scale*(values.battery_eur_per_mwh*(initial_battery-final_battery)
                +values.heat_eur_per_mwh_th*(initial_heat-final_heat)))


def adjusted_offline_rewards(frame: pd.DataFrame,system: dict,cost: dict) -> pd.DataFrame:
    """Account for endpoint inventory on terminal transitions, without mutating logs."""
    result=frame.copy();result['unsettled_reward']=result.reward
    result['inventory_settlement_eur']=0.
    mask=result.terminal.astype(bool)
    if not np.isfinite(result.loc[mask,['battery_soc_mwh','thermal_soc_mwh_th']]).all().all():
        raise ValueError('terminal storage states must be finite')
    values=inventory_values(system,cost);battery,heat=initial_storage(system)
    result.loc[mask,'inventory_settlement_eur']=(
        values.battery_eur_per_mwh*(battery-result.loc[mask,'battery_soc_mwh'])
        +values.heat_eur_per_mwh_th*(heat-result.loc[mask,'thermal_soc_mwh_th']))
    result['reward']=result.reward-result.inventory_settlement_eur
    return result

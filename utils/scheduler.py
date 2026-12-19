"""
Contains all scheduled tasks needed for cleanups, healthchecks etc.
"""
from datetime import datetime, timedelta
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.date import DateTrigger

# from utils.initialization import init_database
# from utils.route_funcs.system_funcs import api_healthcheck, db_healthcheck

SCHEDULER = BackgroundScheduler()

# SCHEDULER.add_job(db_healthcheck, IntervalTrigger(minutes=5))
# SCHEDULER.add_job(api_healthcheck, IntervalTrigger(minutes=10))
# SCHEDULER.add_job(init_database, DateTrigger(datetime.now() + timedelta(seconds=10)))
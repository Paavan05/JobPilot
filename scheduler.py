from apscheduler.schedulers.blocking import BlockingScheduler
from main import app

def run_pipeline():
    print("Running scheduled pipeline...")
    app.invoke({})
    print("Done.")

scheduler = BlockingScheduler()
scheduler.add_job(run_pipeline, "interval", hours=3)

if __name__ == "__main__":
    print("Scheduler started — running every 3 hours.")
    run_pipeline()
    scheduler.start()
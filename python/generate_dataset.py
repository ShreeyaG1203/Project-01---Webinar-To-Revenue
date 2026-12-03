
import numpy as np, pandas as pd, os
rng = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)

# ---- 1. Webinar master (8 fictional webinars) ----
webinars = pd.DataFrame({
 "webinar_id": [f"W{i:02d}" for i in range(1,9)],
 "webinar_title": ["RevOps 101","CRM Hygiene Masterclass","Lead Scoring Workshop","Attribution Basics",
                   "Automating Follow-ups","Pipeline Forecasting","AI for Sales Ops","Webinar ROI Playbook"],
 "webinar_date": pd.date_range("2026-01-15", periods=8, freq="MS") + pd.Timedelta(days=14),
 "duration_min": [60,45,60,45,60,60,45,60],
 "topic_category": ["Foundations","CRM","Lead Mgmt","Analytics","Automation","Analytics","AI","Analytics"],
})

# ---- 2. Campaign master (source + cost per source per webinar) ----
sources = ["LinkedIn Ads","Email Newsletter","Organic Search","Partner Referral","Direct","Google Ads"]
cost_per_reg = {"LinkedIn Ads":40,"Email Newsletter":5,"Organic Search":3,"Partner Referral":12,"Direct":0,"Google Ads":30}
camp = [(f"C{w}{s[:2].upper()}", w, s) for w in webinars.webinar_id for s in sources]
campaigns = pd.DataFrame(camp, columns=["campaign_id","webinar_id","acquisition_source"])

# ---- 3. Leads (800) ----
N = 800
roles = ["Marketing Manager","Sales Manager","Founder/CEO","Operations Manager","Analyst","Student/Other"]
sizes = ["1-10","11-50","51-200","201-1000","1000+"]
src_w = [0.22,0.25,0.18,0.10,0.10,0.15]
role_w = [0.25,0.18,0.12,0.18,0.15,0.12]
size_w = [0.20,0.30,0.25,0.15,0.10]
leads = pd.DataFrame({"lead_id":[f"L{i:04d}" for i in range(1,N+1)],
                      "webinar_id": rng.choice(webinars.webinar_id, N)})
leads["acquisition_source"] = rng.choice(sources, N, p=src_w)
leads["job_role"] = rng.choice(roles, N, p=role_w)
leads["company_size"] = rng.choice(sizes, N, p=size_w)
wd = webinars.set_index("webinar_id")["webinar_date"]
leads["registration_date"] = [wd[w] - pd.Timedelta(days=int(rng.integers(1,22))) for w in leads.webinar_id]
leads["email"] = [f"lead{i}@example.com" for i in range(1,N+1)]
leads["marketing_consent"] = rng.choice(["Yes","No"], N, p=[0.82,0.18])

att_p = leads.acquisition_source.map({"LinkedIn Ads":.35,"Email Newsletter":.55,"Organic Search":.45,
                                      "Partner Referral":.60,"Direct":.65,"Google Ads":.30})
leads["attended"] = (rng.random(N) < att_p).astype(int)
dur = leads.webinar_id.map(webinars.set_index("webinar_id")["duration_min"])
leads["minutes_watched"] = np.where(leads.attended==1, (dur*rng.beta(4,2,N)).round().astype(int), 0)
leads["asked_question"] = ((leads.attended==1) & (rng.random(N)<0.15)).astype(int)
leads["replay_clicked"] = (rng.random(N) < np.where(leads.attended==1,0.15,0.30)).astype(int)
leads["engagement_score"] = (leads.attended*20 + (leads.minutes_watched/dur*40).round()
                             + leads.asked_question*25 + leads.replay_clicked*15).clip(0,100).astype(int)

role_boost = leads.job_role.map({"Founder/CEO":.12,"Sales Manager":.08,"Marketing Manager":.07,
                                 "Operations Manager":.07,"Analyst":.03,"Student/Other":.0})
p_meet = np.where(leads.attended==1, 0.04+role_boost+leads.engagement_score/1000, 0.01)
leads["meeting_booked"] = (rng.random(N) < p_meet).astype(int)
leads["opportunity_created"] = ((leads.meeting_booked==1) & (rng.random(N)<0.55)).astype(int)
leads["deal_won"] = ((leads.opportunity_created==1) & (rng.random(N)<0.30)).astype(int)
base = leads.company_size.map({"1-10":3000,"11-50":6000,"51-200":12000,"201-1000":25000,"1000+":40000})
leads["deal_value"] = np.where(leads.deal_won==1, (base*rng.uniform(0.7,1.3,N)).round(-2), 0).astype(int)
clean_cols = ["lead_id","webinar_id","registration_date","acquisition_source","job_role","company_size",
              "marketing_consent","attended","minutes_watched","asked_question","replay_clicked",
              "engagement_score","meeting_booked","opportunity_created","deal_won","deal_value"]

# ---- 4. Engagement events ----
ev = []
for r in leads.itertuples():
    ev.append((r.lead_id, "registered", r.registration_date))
    if r.attended: ev.append((r.lead_id, "attended_live", wd[r.webinar_id]))
    if r.asked_question: ev.append((r.lead_id, "asked_question", wd[r.webinar_id]))
    if r.replay_clicked: ev.append((r.lead_id, "replay_clicked", wd[r.webinar_id] + pd.Timedelta(days=1)))
events = pd.DataFrame(ev, columns=["lead_id","event_type","event_date"])
events.insert(0,"event_id",[f"E{i:05d}" for i in range(1,len(events)+1)])

# ---- 5. CRM activity ----
crm = []
for r in leads[leads.meeting_booked==1].itertuples():
    crm.append((r.lead_id,"meeting_booked", wd[r.webinar_id]+pd.Timedelta(days=int(rng.integers(1,6))), rng.choice(["Asha","Ravi","Meera"])))
for r in leads[(leads.attended==1)&(leads.meeting_booked==0)].sample(120, random_state=1).itertuples():
    crm.append((r.lead_id,"followup_email", wd[r.webinar_id]+pd.Timedelta(days=1), "Automation"))
crm_activity = pd.DataFrame(crm, columns=["lead_id","activity_type","activity_date","owner"])
crm_activity.insert(0,"activity_id",[f"A{i:04d}" for i in range(1,len(crm_activity)+1)])

# ---- 6. Opportunities ----
o = leads[leads.opportunity_created==1]
opps = pd.DataFrame({"opportunity_id":[f"O{i:03d}" for i in range(1,len(o)+1)],
    "lead_id":o.lead_id.values,
    "stage":np.where(o.deal_won==1,"Closed Won","Closed Lost"),
    "amount":np.where(o.deal_won==1,o.deal_value,(base[o.index]*0.8).round(-2)).astype(int),
    "close_date":[wd[w]+pd.Timedelta(days=int(rng.integers(20,60))) for w in o.webinar_id]})

# ---- Save clean tables ----
leads_clean = leads[clean_cols]
leads_clean.to_csv("data/leads_clean.csv", index=False)
leads[["lead_id","email"]].to_csv("data/lead_emails.csv", index=False)
webinars.to_csv("data/webinars.csv", index=False)
campaigns.assign(cost_per_registration=campaigns.acquisition_source.map(cost_per_reg)).to_csv("data/campaigns.csv", index=False)
events.to_csv("data/engagement_events.csv", index=False)
crm_activity.to_csv("data/crm_activity.csv", index=False)
opps.to_csv("data/opportunities.csv", index=False)

# ---- Dirty version for the cleaning stage ----
raw = leads.copy()
raw["registration_date"] = raw.registration_date.dt.strftime("%Y-%m-%d")
i = rng.choice(N, 40, replace=False); raw.loc[i[:20],"registration_date"] = pd.to_datetime(raw.loc[i[:20],"registration_date"]).dt.strftime("%d/%m/%Y")
raw.loc[rng.choice(N,30,replace=False),"acquisition_source"] = "linkedin ads"
raw.loc[rng.choice(N,20,replace=False),"acquisition_source"] = "Email newsletter "
raw.loc[rng.choice(N,25,replace=False),"job_role"] = np.nan
raw.loc[rng.choice(N,15,replace=False),"marketing_consent"] = np.nan
raw.loc[rng.choice(N,10,replace=False),"minutes_watched"] = -5
raw = pd.concat([raw, raw.sample(25, random_state=3)], ignore_index=True)
raw.to_csv("data/leads_raw_dirty.csv", index=False)

print(len(leads_clean), len(raw), len(events), len(crm_activity), len(opps))
print("reg->att", leads.attended.mean().round(3), "att->meet", (leads.meeting_booked.sum()/leads.attended.sum()).round(3))
print("meet->opp", (leads.opportunity_created.sum()/leads.meeting_booked.sum()).round(3),
      "opp->won", (leads.deal_won.sum()/leads.opportunity_created.sum()).round(3), "revenue", leads.deal_value.sum())

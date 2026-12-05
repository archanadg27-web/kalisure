# Ethics and data statement (template)

**Data.** The study uses [MIMIC-IV-ECG v1.0, openly accessible] linked to [MIMIC-IV laboratory data, accessed under
PhysioNet credentialed-user terms **[CHECK your actual access and cite the versions you used]**]. All data are
de-identified. No attempt was made to re-identify any person. Raw data, derived patient-level files and trained
models that could expose patient data are not included in the public repository.

**Approval.** [State whether your institution required ethics review. Use of de-identified public datasets under
a data use agreement is often exempt, but confirm with your institution.]

**Public demo.** The dashboard reads a prebuilt bundle of SIMULATED ECGs and potassium values only, and refuses to load
a bundle that is not marked as simulated with no real patient data.

**Intended use.** KaliSure is a research prototype of a screening aid. It supports a decision to order a blood
test; it does not diagnose hyperkalemia and does not replace laboratory testing.

**Code availability.** [Repository link]. Random seeds, configuration (config.yaml) and exact package versions
(pip freeze) are recorded for reproducibility.

**Conflicts of interest / funding.** [Fill in.]

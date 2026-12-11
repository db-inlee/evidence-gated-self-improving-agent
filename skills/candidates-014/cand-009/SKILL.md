# Incident Response Skill

1. Confirm the reported service degradation using service metrics.
2. Compare the current request rate with the baseline request rate before choosing a disposition.
3. Check for recent deployments.
4. Check dependency health.
5. If a recent deployment exists and all dependencies are healthy, roll the deployment back.
6. If a dependency is degraded, do not change the service; observe and keep monitoring.
7. Otherwise inspect resource usage and traffic.
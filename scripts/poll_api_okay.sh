until [ "$(curl -s -o /dev/null -w '%{http_code}' https://api.neuralnexus.site/ok)" = "200" ]; do
  echo "$(date +%H:%M:%S) $(curl -sI https://api.neuralnexus.site/ok | awk 'NR==1')"
  sleep 5
done
echo "$(date +%H:%M:%S) 200 OK"c
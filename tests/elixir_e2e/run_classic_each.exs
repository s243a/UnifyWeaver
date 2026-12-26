# One predicate, many one-argument queries, in one Elixir process:
# `elixir run_classic_each.exs <ModuleName> <PredKey> <Arg1> <Arg2> ...`
# prints a line `<Arg> true|false` for each argument, in order. Each query
# gets a fresh WAM state; run_classic.exs, for one query, has the details.
# Arguments are atoms (passed as binaries). A query that raises or takes
# longer than 10 seconds prints `error` or `timeout`.

[mod_camel, pred_key | args] = System.argv()
[pred_name, "1"] = String.split(pred_key, "/")
pred_module = Module.concat([mod_camel, Macro.camelize(pred_name)])

first = ["wam_runtime.ex", "wam_dispatcher.ex"]
rest = File.ls!(Path.join(__DIR__, "lib")) |> Enum.filter(&String.ends_with?(&1, ".ex"))
Enum.each(first ++ (rest -- first), &Code.require_file("lib/#{&1}", __DIR__))

Enum.each(args, fn arg ->
  task =
    Task.async(fn ->
      try do
        case apply(pred_module, :run, [[arg]]) do
          {:ok, _} -> "true"
          :fail -> "false"
          _ -> "error"
        end
      catch
        _, _ -> "error"
      end
    end)

  answer =
    case Task.yield(task, 10_000) || Task.shutdown(task, :brutal_kill) do
      {:ok, a} -> a
      _ -> "timeout"
    end

  IO.puts("#{arg} #{answer}")
end)

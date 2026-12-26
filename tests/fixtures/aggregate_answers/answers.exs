# Prints every answer of one-argument predicates: a line "<key> <A1> <A1> ..."
# for each key: `elixir answers.exs <ModuleName> <pred/1> <pred/1> ...`, in a
# generated project. WamRuntime.next_solution/1 backtracks into the machine
# after an answer, so no aggregate takes part. Prints `more` after 20 answers; a
# predicate that takes longer than 10 seconds prints `timeout`.

[mod_camel | keys] = System.argv()

first = ["wam_runtime.ex", "wam_dispatcher.ex"]
rest = File.ls!(Path.join(__DIR__, "lib")) |> Enum.filter(&String.ends_with?(&1, ".ex"))
Enum.each(first ++ (rest -- first), &Code.require_file("lib/#{&1}", __DIR__))

defmodule Answers do
  def all(result, n \\ 0)

  def all({:ok, state}, n) when n < 20 do
    next =
      try do
        WamRuntime.next_solution(state)
      catch
        {:fail, _} -> :fail
      end

    [display(state.regs[1]) | all(next, n + 1)]
  end

  def all({:ok, _}, _), do: ["more"]
  def all(:fail, _), do: []

  defp display(n) when is_integer(n), do: Integer.to_string(n)
  defp display(v), do: v |> inspect() |> String.replace(" ", "")
end

Enum.each(keys, fn key ->
  [name, "1"] = String.split(key, "/")
  module = Module.concat([mod_camel, Macro.camelize(name)])
  task = Task.async(fn -> Answers.all(apply(module, :run, [[{:unbound, 0}]])) end)

  answers =
    case Task.yield(task, 10_000) || Task.shutdown(task, :brutal_kill) do
      {:ok, a} -> a
      _ -> ["timeout"]
    end

  IO.puts(Enum.join([key | answers], " "))
end)

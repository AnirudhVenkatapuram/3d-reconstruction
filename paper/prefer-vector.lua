-- Build PDFs with vector plots and keep PNGs for the HTML version.
function Image(image)
  if FORMAT == "latex" then
    local pdf = image.src:gsub("%.png$", ".pdf")
    if pdf ~= image.src then
      local file = io.open(pdf, "rb")
      if file then
        file:close()
        image.src = pdf
      end
    end
  end
  return image
end
